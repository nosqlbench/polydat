---
type: specification
title: Library Catalog
timestamp: 2026-12-11
description: What a node is, the authoring contract, cost classes, and why the node registry is open.
tags: [library]
---

# Library Catalog

This document specifies the Polydat node library: what a node is, the
authoring contract, the wire cost classes, registration, and why the
registry is open. The library provides deterministic, composable functions
for data generation; nodes are registered in the DSL compiler's function
registry and are available by name in `.polydat` source. The library lives
in `polydat-nodes/src/`; `polydat-core/src/library/` holds the adapters,
passthroughs, constants, assertions, and tile nodes the compiler
synthesizes, plus the conversion, formatting, JSON, data-file, diagnostic,
context, logging, vector, and fixed-value nodes the runtime ships itself.
This document is not a listing; the nodes themselves are in the
[node reference](../reference/nodes.md).

**Related specifications:** the node-metadata contract every entry
satisfies is in
[composition_substrate.md §2 (slot contract)](composition_substrate.md);
fusion of catalog nodes is in
[graph_compiler.md §5](graph_compiler.md); virtual-node
registration is in
[expression_engine.md §5.5](expression_engine.md).

## The node contract

A node is a value implementing `PolydatNode` (`polydat-core/src/ast.rs`).
Two methods are required and every other one has a default. A node must
state what it *is* (`meta`) and what it *computes* (`eval`); it may
additionally declare properties that the compiler and the faster
engines use to optimize it. A node that declares nothing beyond the two
required methods still runs correctly on all four engines (the
interpreter, the closure tier, native, and pure native), through the
interpreter's typed path: `eval` over `Value`s.

```rust
pub trait PolydatNode: Send + Sync {
    fn meta(&self) -> &NodeMeta;
    fn eval(&self, inputs: &[Value], outputs: &mut [Value]);

    fn scratch_layout(&self) -> Vec<ScratchElem> { … }
    fn eval_in(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) { … }
    fn commutativity(&self) -> Commutativity { … }
    fn accepts_none_inputs(&self) -> bool { … }
    fn compiled_u64(&self) -> Option<CompiledU64Op> { … }
    fn compiled_slot(&self, wire_types: &[PortType]) -> Option<CompiledSlotKit> { … }
    fn jit_constants(&self) -> Vec<u64> { … }
    fn purity(&self) -> Purity { … }
    fn simd_variant(&self) -> Option<SimdVariant> { … }
    fn fusion_subgraph(&self) -> Option<FusionSubgraph<'_>> { … }
}
```

**The two required methods.** `meta()` returns the `NodeMeta` that
names the node for the DSL and for diagnostics and declares its ports:
`ins` as `Slot`s (each a wire or a const) and `outs` as `Port`s, each
typed. `eval(inputs, outputs)` computes the node: it reads one `Value`
per input from `inputs` and writes one `Value` per output into
`outputs`. The port declarations are the slot contract every entry in
the catalog satisfies, specified in
[composition_substrate.md §2](composition_substrate.md). The assembler
checks arity and types against them, so `eval` may assume its slices
have the right length and hold the right variants, and need not
re-check them.

**The optional declarations**, grouped by the part of the system that
reads them:

- **The runtime reads `purity()` and `accepts_none_inputs()`.**
  `purity()` states whether the node's output is a function of its
  inputs (D2): `Pure` by default, `SideChannel` for a node with an
  observable effect (logging, file writes), and `Nondeterministic` for
  one that keeps state across evaluations. The runtime caches the output
  of `Pure` and `SideChannel` nodes and returns it without re-running
  the node while it is current (the clean-flag cache of
  [runtime_model.md](runtime_model.md) R1); a `Nondeterministic` node's
  output is kept only within one read, and every read that reaches the
  node runs it again (R1.v). A node that declares the wrong purity
  therefore returns values that depend on how often it was pulled.
  `accepts_none_inputs()` returns `true` to opt the node out of the
  kernel's None-in-None-out propagation, under which any `None` input
  makes the output `None` without running the node. The coalescing nodes
  opt out, since their purpose is to distinguish a present value from an
  absent one ([none_semantics.md](none_semantics.md)).
- **The compiler reads `commutativity()` and `fusion_subgraph()`.**
  `commutativity()` states which inputs are interchangeable, so a
  rewrite may reorder them. `fusion_subgraph()` is implemented by the
  synthetic nodes the compiler creates when it fuses several nodes into
  one, and returns the member nodes the fusion replaced. Program-identity
  hashing walks through the fusion node into those members, so the same
  source produces the same hash whichever mix of engines compiled it.
- **The faster engines read `compiled_u64()`, `compiled_slot()`,
  `jit_constants()`, and `simd_variant()`.** The first two return the
  node's **kit**: the compiled closure the closure tier runs and native
  code calls for a node it has no native lowering for (see
  [The kit each shape yields](#the-kit-each-shape-yields)).
  `jit_constants()` returns the constants a native lowering bakes into
  its code, and `simd_variant()` names a vectorized variant of the node.
  Each is optional: a node that returns `None` runs on the typed path
  and loses nothing else. The engines consult them in order: the u64
  closure first, since a pure-scalar node needs nothing else; then the
  slot kit, for nodes with typed-slice ports; then the JIT constants;
  then the SIMD variant, which the planner still validates against
  types, purity, and lowering before it promotes anything.
  Every form of a node computes what its `eval` computes, for every
  input: the engines pick a form by what the node offers, not by what
  it answers. A compile-constant step is folded through `eval` on every
  engine ([engines.md](engines.md) §3.1), and each answer must be of
  its output's declared type, or the build fails. A form that cannot
  say what `eval` says, as a u64 kit cannot say `None`, is not offered
  for a node whose `eval` can answer it; a node that answers `None`
  takes it through the typed path ([none_semantics.md](none_semantics.md)).
  A host node whose forms disagree folds to the same constants on every
  engine, `eval`'s, and gets different answers on different engines
  for the steps that are not constant.
- **The kernel reads `scratch_layout()` and `eval_in()`.**
  `scratch_layout()` declares the per-kernel working storage (scratch)
  the node needs, and `eval_in(scratch, inputs, outputs)` is `eval` with
  that storage passed in. Scratch storage belongs to the evaluating
  kernel, never to the node, because one node value is shared by every
  kernel created from the program. A node that works over `Value`s alone
  declares no scratch, which is every node but a native cone.

## Wire cost classes

Some node inputs are **configuration wires** — changing them
invalidates expensive internal state (e.g., recomputing a
lookup table for weighted selection). Other inputs are
**data wires** — cheap per-cycle values that drive the
node's primary computation.

Node metadata declares the cost class of each input port through
`WireCost`:

| Class | Semantics | Example |
|-------|-----------|---------|
| `config` | Expensive to change. Initializes internal state (LUT, distribution table). Expected to be wired to effectively-const sources (per [Evaluation Model](evaluation_model.md): compile-const, scope-init, or iteration externs). | `weighted_strings` weights parameter |
| `data` | Cheap dynamic input. The node's primary computation path. | `hash` input value, `mod` dividend |

The compiler warns when a `config` wire is connected to a
cycle-time source. Strict mode promotes that diagnostic to a
compile error. `WireCost` is a `Port` field (`Port::wire_cost`) rather than a
runtime type rule; a data wire and a configuration wire pass
values through the same typed slot ABI.

---

## Node design notes

### Predicate names

A node whose name begins with `is_`, `has_` or `can_` answers exactly
one output, of type `bool` (or `None` where it has no answer), so its
call is a `bool` expression, assigned wherever a `bool` is:
`ok := is_stable(w)`, `!is_stable(w)`, `if(is_stable(w), a, b)`. A node
whose answer is structured, or not a `bool`, does not carry one of these
prefixes: the level and the verdict of a window together are
`stability(w)`, whose verdict alone is `is_stable(w)`.

The rule is enforced for every node, built-in or a host's:
- `#[polydat_node]` refuses, when the host's crate compiles, a node so
  named that does not return `bool` or `Option<bool>`;
- a node a factory registers by hand under such a name with other
  outputs is refused when a program calls it (``… is named as a
  predicate (`is_…`), so it answers exactly one bool, and its
  registration answers (f64, bool) …``).

### Truth-valued nodes answer `bool`

A node whose answer is yes or no answers a `bool`, as a comparison
does: `vec_contains_<t>`, `vec_set_eq_<t>` and `vec_eq_<t>` for every
carrier and `str`, `regex_match` and `pattern_match`, `truth`,
`admitted_rows_contain`, `coin_flip`, `random_bool`, `fair_coin`,
`unfair_coin`, `n_of`, `is_stable`, and `stability`'s `stable` output.
A `bool` is
carried as the word `0` or `1`, so native code runs each as it ran an
integer answer, and it reads as written wherever a truth is read:
`!vec_contains_i32(v, x)` is the logical negation (`bool_not`), `&&`
and `||` combine it with no reading of its truth first, `if(…)` and
the library's `select` take it as their condition in their `bool` form,
and `if(c, a, b)` over two of them is a `bool` (`select_bool`). Where a
number is wanted it is `1` or `0`, through the catalog's exact widening
([Type System](type_system.md) §1.4): `vec_contains_i32(v, x) + 1`,
`sum` over coins. Written out it is `true` or `false`.

A count or a position is an integer, not a truth value, even where it
is often `0` or `1`: `vec_len_<t>`, `vec_position_<t>`,
`vec_count_below_<t>`, `vec_intersect_count_<t>`, `array_len`,
`emit_row`'s count. A node that asserts a condition and passes its
input through is named `assert_*` (`assert_positive`,
`assert_in_range`, `assert_one_of`, `assert_matches`,
`assert_defined`) and answers its input, not the outcome of the check;
the predicate over each condition is a comparison, `vec_contains` or
`regex_match`. `chance` answers the `f64` `1.0` or `0.0`, the
indicator of the event `unfair_coin` answers as a `bool`, for
arithmetic that counts it. A new node whose answer is yes or no
returns `bool` from its `#[polydat_node]` body.

### One name per operation

Each operation has one name. Where a family has a form per type, the
forms keep their typed names (`vec_len_i32`, `sum_f64`) and the family
has one more, overloaded on its arguments (polydat_grammar.md §18.1):

- **By operator family** (`Overload::variadic`, `Overload::by_family`):
  `sum`, `product`, `min`, `max`, `clamp` and `abs` build the form of
  their arguments' family, as an operator does (§6.2): `u64` over
  unsigned integers and `bool`s, `i64` over integers `i64` holds with
  one signed, `f64` beside a float. `abs` has no `u64` form.
- **By lane** (`Overload::by_lane`): every list family, `vec_len`,
  `vec_at`, `vec_slice`, `vec_tail`, `vec_last`, `vec_min`, `vec_max`,
  `vec_contains`, `vec_position`, `vec_count_below`,
  `vec_intersect_count`, `vec_set_eq` and `vec_eq`, builds the form of
  its list's lane, `str` included, so a list is never converted to
  reach a form. `x[i]` and `x[lo..hi]` are `vec_at` and `vec_slice`
  written as the grammar's postfix (polydat_grammar.md §6.4).
- **By the literal**: a list literal with an element computed per
  cycle builds `vec_of_u64`, `vec_of_i64`, `vec_of_f64`, `vec_of_bool`
  or `vec_of_str` by its elements' kind and family (polydat_grammar.md
  §2.5). The literal is the operation's name, so the family has no
  overloaded name of its own; the typed forms stay callable.
- **By agreement** (`Overload::new`): `vec_add`, `vec_dot` and the other
  float vector families, and `select`.

The conversions from a float to a `u64` are one per rounding:
`trunc_u64`, `round_u64`, `floor_u64`, `ceil_u64`. A hash has one name
(`xxhash3`). There is no alias mechanism: a second name for an
operation is a second thing to read, and is not added. So a list's
length is `vec_len`, its last element `vec_last` and its trailing
window `vec_tail`, never a bare `len`, `last` or `tail`, and the
ceiling of a float as a count is `ceil_u64`. A list's first element is
`x[0]`, `vec_at(x, 0)`, which needs no name of its own; its last has
one because `x[vec_len(x) - 1]` wraps for an empty list, where
`vec_last` is `None`. `clamp` takes its bounds as constants; a bound
computed per cycle is `min(max(x, lo), hi)`, over wires.

### Branched dispatch and structured-body assertions

`pick` and `exactly_one_value` back the runtime-feature-detection
pattern, which a host exposes as a workload surface: probe once,
record what was found in booleans, and dispatch on them later.

#### `pick` — semantics

`pick(b0, …, bN-1, v0, …, vN-1)` is a variadic dispatcher over 2N
wires: N selectors and N values. Exactly one selector must be `true`;
the node returns the matching value.

- Evaluates all 2N inputs (no short-circuit; Polydat is data-flow).
- Counts how many of `b0..bN-1` are `true`.
  - Exactly one true → return the corresponding `vi`.
  - Zero true → eval-time error: "pick: no selector matched
    (all N booleans false); workload author guarantees one of
    {b0, …, bN-1} is true at this point."
  - Two or more true → eval-time error: "pick: multiple
    selectors matched (positions b1, b3, …); selectors must be
    mutually exclusive", followed by the same hint.
- Errors are reported through the failure contract, so the operator
  sees the function name, the result-wire context, and the
  inputs, on all four engines (the interpreter, the closure tier,
  native, and pure native).

**Argument shape.** Selectors and values are split into two
halves rather than interleaved `(b0,v0,b1,v1,…)`. The split
form scans more cleanly for long lists
(`pick(has_sai, has_idx, has_dse, "tbl_a", "tbl_b", "tbl_c")`),
composes naturally with construction helpers (operators pull
the two lists from separate variables), and catches a missing
pair at compile time as "odd total" — a more direct diagnostic
than the interleaved form's "value missing in last pair".

**Type rules.**

- Each `bi` is a `Bool` slot. A wire of another type that has a
  class-A adapter to `bool` (the numeric types) is adapted, as on
  any `bool` parameter, so `pick(cycle, "p")` compiles and selects on
  `cycle != 0`. A wire with no such adapter (a `str`, for one) is
  refused at assembly, and under `strict` every non-bool selector is
  refused.
- All `vi` MUST share a common type (`Str`+`Str`, `U64`+`U64`,
  etc. — no implicit promotion). The output type is the type of the
  first value wire.
- Mixing types in the value slots is an eval-time error naming the
  first mismatched index and both types: "pick: value v2 has type …
  but v0 has type …; all value inputs must share a common type".

**Variadic registration.** Registers through the macro's
split-halves variadic shape (two `&[T]` arguments,
`variadic_min = 1`), which advertises
`Arity::VariadicWires { min_wires: 2 }`, checks the even total
and the minimum of one pair when the node is built, and hands the body the two halves directly:
selectors at `inputs[0..N]`, values at `inputs[N..2N]`.

**Diagnostic guidance** is a static suffix added by the
`pick` node's panic handler — generic enough to fit every
misuse without guessing the workload's structure:

```text
pick: no selector matched (all N=2 booleans false)
  ↳ in 'target_index_table' (pick)
     while evaluating <op-template `indexes_present`>
  ↳ inputs: [Bool(false), Bool(false), Str("system_views.sai_column_indexes"), Str("system_views.indexes")]
  ↳ hint: did the probe phase that sets these booleans run
     before this phase? Check scenario-tree DFS order or
     declare a `detect_*` phase ahead of consumers.
```

#### `exactly_one_value` — motivation and semantics

The motivating use case is a query whose result body is a single
row × single text column carrying schema text. To regex-match
against that text, the workload needs to **unwrap** the structural
body — extract the one-and-only text value — before applying
`regex_match`.

`exactly_one_value(body)` asserts the shape explicitly. The library
does not provide an implicit projection in which a host's
`body.to_text()` would choose unary extraction or JSON
stringification based on the body's shape: a body that silently
changed shape would change the text and the match with it, and the
failure would surface as a wrong result rather than an error.

**Semantics.**

- Walk the body's rows (must be one), columns (must be one),
  cells (must be one).
- If exactly one row × one column × one cell, return the
  cell value.
- Otherwise eval-time error: `"exactly_one_value: expected
  unary structure (1 row × 1 column), found <r> rows × <c>
  columns"`.

The error flows through the failure contract; the operator
sees the function name, the result-wire context, and the
body's actual shape. Matching a regex against such a body takes two
steps: extract the unary value with `exactly_one_value`, then apply
`regex_match` to it. `exactly_one_value` is type-agnostic at the substrate layer:
the body is a structural value wide enough to round-trip through
the JSON representation.

### Stability over several scales

`stability(samples, margin, min_samples)` answers whether one window
has settled, and its level. `stability_profile` characterizes a window
at several scales in one evaluation (issue #2):

```text
stability_profile(samples: vec_f64, scales: vec_u64, unit: str = "elements",
                  timestamps: vec_i64 = [], buckets: u64 = 0,
                  reducer: str | fn(vec_f64) -> f64 = "mean",
                  margin: f64 = 0.05, min_samples: u64 = 4, floor: f64 = 1.0)
  -> {n: vec_u64, covered: vec_u64, center: vec_f64, mean: vec_f64, stddev: vec_f64,
      cv: vec_f64, mad_rel: vec_f64, min: vec_f64, max: vec_f64, range_rel: vec_f64,
      slope_rel: vec_f64, drift_rel: vec_f64, stable: vec_bool,
      settled_scale: u64, settled_value: f64}
```

Every list member is aligned with `scales`, position `i` describing
`scales[i]`:

- **Windows.** Each scale `S` is a trailing window of `samples`, oldest
  first. With `unit = "elements"` it is the last `S` samples, or all of
  them when there are fewer (`covered[i] < S` shows the shortfall).
  With `unit = "ms"` it is the samples whose timestamp is in `(t_last -
  S, t_last]`, `t_last` the newest; `timestamps` holds one per sample,
  in non-decreasing order.
- **Buckets.** With `buckets = B > 0` a window is split into `B` equal
  sub-windows, runs of its samples or spans of its time, each reduced to
  one value by `reducer`, and the statistics are taken over those
  values; an empty bucket is skipped, so `n[i]` counts the buckets that
  carried data. With `B = 0` they are taken over the samples, `n[i] =
  covered[i]`. The built-in reducers are `mean`, `median`, `sum`,
  `count`, `min`, `max`, `rate` (a bucket's sum over its duration in
  milliseconds, `ms` only), and the quantiles `pNN` and `pNN.N` from `p0`
  to `p100`, linear between the two nearest ranks. `reducer` also takes
  a function `fn(vec_f64) -> f64` ([module_system.md](module_system.md)
  §8.2): a module or a library node by name (`reducer: my_mean`,
  `reducer: vec_max_f64`), or a partial application whose filled
  arguments are constants (`reducer: scaled_sum(_, 2.0)`), which
  reduces each bucket's samples; a bucket it answers `None` for is
  skipped as an empty one is, and a window whose every bucket is skipped
  has no profile.
- **Statistics.** With `d = max(|center|, floor)`: `center` is the
  median, `mean`, `stddev` (population), `min` and `max`; `cv = stddev /
  d`; `mad_rel` is the median absolute deviation from `center` over `d`;
  `range_rel = (max - min) / d`; `slope_rel` is the least-squares slope
  per sample or per millisecond (a bucket at its midpoint) over `d`; and
  `drift_rel` is the mean of the last `⌊n/2⌋` values less the mean of
  the first `⌊n/2⌋`, over `d`. One value has no slope and no drift: both
  are 0.
- **Verdict.** `stable[i]` is `true` when `n[i] >= min_samples`, `cv[i]
  <= margin` and `|drift_rel[i]| <= margin`, each tested as a spread
  within `margin · d` as `stability` tests it, and `false` otherwise: the drift
  term keeps a slow ramp from passing on low dispersion alone.
  `settled_scale` is the smallest stable scale and `settled_value` its
  center, and both are `None` when no scale is stable, not `0` and NaN.
  A host that needs the verdict alone reads `p.settled_scale > 0`, which
  is `None` when nothing has settled, or `has_value(p.settled_scale)`,
  which is `false` then.

With one scale equal to the number of samples, no buckets and the drift
ignored, `center` is `stability`'s `level` and the spread test is its
`stable`.

`samples`, `scales` and `timestamps` are wires, and the rest are
constants of the node. So a window and its scales may be computed per
cycle: a trailing window cut from a host's samples (`vec_tail(rates,
n)`, `rates[lo..]`) and a scale list made of values the program computes
(`[n]`, polydat_grammar.md §2.5) reach it as any list does, and a scale
list whose values the build does not know is checked when the node
runs, where one that is empty, not above 0, not ascending or below
`buckets` makes every member `None`, as any computed argument with no
answer does. The constants, `unit`, `buckets`, `reducer`, `margin`,
`min_samples` and `floor`, are fixed when the program is built: a
module that passes one on takes it as a literal or a `const`. A window
whose length is computed per cycle, and its one scale:

```text
settled(rates: vec_f64, step_s: f64, round: f64, margin: f64) -> (ok: bool) := {
    n  := min(max(ceil_u64(round / (step_s * vec_last(rates))), 6), vec_len(rates))
    p  := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin: margin)
    ok := has_value(p.settled_scale)
}
```

Each scale qualified by its own condition, folded over the profile's
members beside the scales they describe (comprehension_forms.md §3.3):

```text
qualifies(s: bool, c: f64, k: u64, step_s: f64, round: f64) -> (ok: bool) := {
    ok := s && c * step_s * k >= round
}
p  := stability_profile(w, [6, 12, 24, 48, 120], buckets: 6, margin: 0.05)
ok := any_of(for (s, c, k) in (p.stable, p.center, [6, 12, 24, 48, 120]),
             map: qualifies(_, _, _, step_s: step_s, round: round))
```

`tests/windowed_rule.rs` runs both on every engine, pure native among
them, for windows that settle, windows that settle nowhere and windows
too short for a profile: there `has_value` reads the presence the
profile's step writes ([engines.md](engines.md) §3.3, "Pure native and
a node's `None`").

The node is a pure function of the window the host owns, as `stability`
is: no answer depends on an earlier evaluation, and every member comes
from one evaluation. The cost is linear in the window's length per scale
per evaluation, the median, the MAD and the quantiles taken by selection
in one working buffer. Each kernel state keeps that buffer and the lists
in storage of its own (`state = …`), and on the closure tier and native
the step runs the node's members kit (`compiled_members = …`, "The kit
each shape yields") over its own scratch entries, so an evaluation past
the first allocates nothing there with a built-in reducer; the
interpreter allocates only the lists it hands on.

A constant argument with no answer is refused when the program is built:
an unknown `unit` (`bad constant stability_profile: unit: unknown unit
"bogus"; the units are "elements" and "ms"`) or `reducer`, `rate` with
`elements`, a `margin` below 0, `min_samples` below 2, a `floor` that is
not a positive finite number; and, through the node's rule over the
inputs the build knows ("Parameter resolution and validation"), `scales`
that are empty, not above 0 or not ascending, an element scale below
`buckets`, and with `ms` timestamps that are missing (`port 'timestamps'
of 'p' (stability_profile) must be one timestamp per sample when unit is
"ms", but its source is the constant []: the call has no answer for any
input`, for `p := stability_profile(…)`), out of order, or not one per
sample. A computed
argument with no answer, and an empty window, make every member `None`.

The timestamps' length is checked against the samples' only where the
build knows both. With constant timestamps and samples the program
computes, an extern or a binding of the cycle, the build knows the
timestamps' length but not the samples', which a run decides, so the
program builds, and a run whose samples are not one per timestamp has
no answer: every member is `None`, on every engine, as for any other
computed argument with none. A host that fixes the window's length
checks it there, or makes the timestamps of the same computation as the
samples:

```text
extern xs: vec_f64 = [1.0, 2.0, 3.0]
p := stability_profile(xs, [10], "ms", [1, 2])   # builds; p.n, p.center, … are None while xs holds 3 samples
q := stability_profile([1.0, 2.0, 3.0], [10], "ms", [1, 2])   # refused: port 'timestamps' of 'q' (stability_profile) must be one timestamp per sample (3) …
```

The example from the issue, per-second samples over the last 15 s to
300 s in 6 buckets reduced by their mean:

```text
profile := stability_profile(xs, [15000, 30000, 60000, 120000, 300000], "ms", ts, 6, "mean", 0.10, 6)
settled := profile.settled_scale > 0
```

Its `settled_*` members may be `None` while the rest have values, which
no compiled slot can say, so the node runs over typed values on every
engine that keeps a `None` (`NotNative::AnswersNone`). Pure native runs
its members kit: `has_value(profile.settled_scale)` and a
`default_or` of a settled member answer there as everywhere, a member
no one reads fails nothing, and a read of a settled member that is
`None` by a host, or by a step that would propagate it, fails naming
the member ([engines.md](engines.md) §3.3, "Pure native and a node's
`None`").
### Reducers

The standard library's reductions over a comprehension are polydat
modules (`polydat-core/stdlib/reducers.polydat`), written with `fold`
([Comprehension Forms](comprehension_forms.md) §9.5.5), so a program's
own reducer is the same kind of thing. Each takes the comprehension as
a parameter of the comprehension type `for` and the map that answers a
sample per tuple as a function `fn(...) -> f64` ([Module
System](module_system.md) §8), folds in the comprehension's order, and
holds only its accumulator:

| Reducer | Answers | For no sample |
|---|---|---|
| `count_of(source, map)` | how many samples there are | `0` |
| `sum_of(source, map)` | their sum, by Kahan's compensated summation | `0.0` |
| `mean_of(source, map)` | their mean, by Welford's algorithm | `None` |
| `variance_of(source, map)` | their sample variance, `m2 / (n - 1)`, by Welford's algorithm | `None` (also for one sample) |
| `min_of(source, map)`, `max_of(source, map)` | the least and the greatest | `None` |
| `ewma_of(alpha, source, map)` | the exponentially weighted mean of weight `alpha`, the first sample its start | `None` |
| `any_of(source, map)` | whether some sample is `true`, the map a `fn(...) -> bool` | `false` |
| `all_of(source, map)` | whether every sample is `true`, the map a `fn(...) -> bool` | `true` |

A sample that is `None` is skipped, as an SQL aggregate skips a NULL: it
is not counted and does not move the accumulator. `any_of` and `all_of`
fold their truths with `any_step` (`b || x`) and `all_step` (`b && x`)
over every tuple: a fold visits each tuple of its comprehension, so
neither stops at the first tuple that decides it, and their cost is the
comprehension's length, as every reducer's is. The steps and their
accumulators are exported with them, for a program that folds them
itself: `type Welford := {n: u64, mean: f64, m2: f64}` with `welford`,
`welford_init()` and `welford_step`; `type KahanSum := {sum: f64, c: f64}`
with `kahan` and `kahan_step`; `type Extremum := {n: u64, m: f64}` with
`extremum`, `min_step` and `max_step`; `type Ewma := {n: u64, v: f64}`
with `ewma` and `ewma_step`; `count_step`; and `any_step` and
`all_step`, over `bool`s. Each skips a `None`
sample with `has_value(x)`, the one test of absence over a value of any
type, and each reducer answers `None` with `value_if(cond, value)`,
which is `value` when `cond` holds and `None` otherwise.

Three steps have inverses, which a fold over a sliding window of a
stream takes as its `unstep:` ([Comprehension Forms](comprehension_forms.md)
§9.5.6): `welford_unstep` removes a sample from a Welford accumulator,
`kahan_unstep` from a compensated sum (the step of `-x`), and
`count_unstep` from a count; each leaves a `None` sample as it is.
`min_step`, `max_step` and `ewma_step` have none, and a window over them
is refolded. Every reducer over a stream is a carried fold
([carried_folds.md](carried_folds.md) §3.3): `mean_of(for x in rates,
map: x)` folds each appended element once.

A distributed stream's folds ([carried_folds.md](carried_folds.md)
§3.12) are written as a lift, a combine and an identity, and the
library has one of each for three accumulators: `welford_of(x)` with
`welford_merge(a, b)` (the combine of Chan, Golub and LeVeque) and
`welford_init()`; `kahan_of(x)` with `kahan_merge(a, b)` (the second's
sum, then its lost low-order part, into the first) and `kahan(0.0,
0.0)`; and `extremum_of(x)` with `min_merge(a, b)` and `max_merge(a, b)`
and `extremum(0, 0.0)`. A lift of a `None` sample is the accumulator of
no sample, and each combine leaves the other accumulator exactly as it
is beside that one. A combine of floats rounds, so the last bits depend
on the order the accumulators meet in.

The segmenting reducers cut a stream into segments and answer the
stream of their products ([carried_folds.md](carried_folds.md) §3.4,
§3.6.1): each is a module whose output is a stream, taking the source,
a clause over a stream, the map, the split, a `fn(...) -> bool` of the
split's names (or `false`, which leaves every close to the host), and
`keep`, a constant, the products kept:

| Segmenting reducer | Each product |
|---|---|
| `welford_segments(source, map, split, keep)` | the segment's `Welford` |
| `kahan_segments(source, map, split, keep)` | its compensated sum, a `KahanSum` |
| `count_segments(source, map, split, keep)` | its count of samples, a `u64` |
| `min_segments(source, map, split, keep)`, `max_segments(source, map, split, keep)` | its least and greatest, an `Extremum` |
| `ewma_segments(alpha, source, map, split, keep)` | its exponentially weighted mean, an `Ewma` |

`phases := welford_segments(for s in samples, map: s.rate, split: s.phase
!= prev.phase, keep: 16)` is the stream of the phases' accumulators,
read as lists (`phases.mean`), counted (`stream_count(phases)`) and
closed by the host by its name (`Kernel::close_segment("phases")`). A
segment's mean as `mean_of` answers it is `value_if(w.n > 0, w.mean)`
per product.

The count is `count_of`; a partition's count of partitions is the
library node `partition_count_of`, named for what it counts, so the
standard library's reducer takes the plain name.

Median, MAD and quantiles are not reducers: they need the window or a
sketch, so they are nodes over a list.

### List reductions

`vec_sum_<t>`, `vec_mean_<t>` and `vec_variance_<t>` exist for every
numeric list carrier, `<t>` one of `u64`, `i8`, `i16`, `i32`, `i64`,
`f16`, `f32` and `f64`, and `vec_sum`, `vec_mean` and `vec_variance` are their
one name, resolved by the list's lane as the list families' are. They
are the companions of the reducers for data that already is a list (an
extern list, a dataset column), and run the reducers' arithmetic in the
list's order, so a list's mean is the one `mean_of` answers over its
elements:

- `vec_sum_<t>` of a signed integer carrier is the exact sum as an
  `i64`, `None` when `i64` does not hold it; of `u64`, the exact sum as
  a `u64`, `None` past `u64::MAX`; of a float carrier, the Kahan sum as
  an `f64`. An empty list's sum is `0`.
- A list of truth values has `vec_count_true_bool` (`vec_count_true`),
  how many hold, a `u64` that always exists: a count is what adding
  verdicts means. `vec_sum` over a `vec_bool` widens it to `vec_u64`,
  the first form each reduction lists, and answers the same count as a
  `u64` that may be `None`.
- `vec_mean_<t>` is the Welford mean as an `f64`, `None` for an empty
  list.
- `vec_variance_<t>` is the Welford sample variance as an `f64`, `None`
  for fewer than two elements.

### Vector identity and facet ordinal lists

`vec_eq_<t>(a, b)` exists for every vector carrier and for a list of
strings: `vec_eq_f16`, `vec_eq_f32`, `vec_eq_f64`, `vec_eq_i8`,
`vec_eq_i16`, `vec_eq_i32`, `vec_eq_i64` and `vec_eq_str`. Each returns a `bool` that is `true` when the two
vectors have the same length and every element pair is equal. A float
element is compared as an IEEE number, as `f64_eq` compares it, so
`-0.0` equals `0.0` and a NaN equals nothing, so a vector holding one
equals no vector, itself included; an integer element is compared by
value. A length mismatch is `false`, and two empty vectors are equal. Order and repetition count,
which distinguishes `vec_eq_i32` from `vec_set_eq_i32`. None of them has
a native lowering: each runs its kit on the closure tier and from native
code.

Every list family exists for every numeric vector carrier, as
`vec_eq_<t>` does, `<t>` one of `u64`, `i8`, `i16`, `i32`, `i64`, `f16`,
`f32` and `f64`:
`vec_len_<t>(v)`, `vec_at_<t>(v, i)`, `vec_min_<t>(v)`,
`vec_max_<t>(v)`, `vec_contains_<t>(v, x)`, `vec_position_<t>(v, x)`,
`vec_count_below_<t>(v, x)`, `vec_intersect_count_<t>(a, b)` and
`vec_set_eq_<t>(a, b)`. They read a vector as a list: how many
elements, what one holds, the least and the greatest, whether and
where a value appears, how many are below it, and how two lists
compare as sets. Whether a value appears (`vec_contains_<t>`) and
whether two lists hold one set (`vec_set_eq_<t>`) are `bool`s, as
`vec_eq_<t>` is; a count and a position are `u64`s. A signed integer
element comes out as an `i64`, a `u64` element as itself and a float one
as an `f64`, each exactly, and the value `x` asked about is of that
type, so two float elements equal as stored compare equal through
`f64_eq`, which is how a ground-truth audit tests two stored neighbor
distances for a tie. An integer `x` the carrier cannot hold is in no
list of it, never wrapped into the carrier's range.

A list of truth values (`vec_bool`) has the families that do not order
elements, `<t>` = `bool` (`vec_len_bool`, `vec_at_bool`,
`vec_contains_bool`, `vec_position_bool`, `vec_intersect_count_bool`,
`vec_set_eq_bool`, `vec_eq_bool`), each element a `bool`, and
`vec_count_true_bool`, how many hold (List reductions, below). Truth
values have no order of their own, so `vec_min`, `vec_max` and
`vec_count_below` reach a `vec_bool` through its widening to `vec_u64`,
each `true` a `1`, the `u64` form being the first each name lists.

Integer elements compare as integers, and float elements as IEEE
numbers, as `f64_eq` and `f64_lt` compare them: a NaN equals nothing,
itself included, and is below nothing, and `-0.0` equals `0.0`. So a
NaN is never found (`vec_contains` is `false` and `vec_position` the
length), is counted in no intersection, and makes a list set-equal to
no list, itself included, while `-0.0` and `0.0` are one value to
`vec_contains`, `vec_position`, `vec_intersect_count` and
`vec_set_eq`, and neither is below the other. `vec_min` and `vec_max`
order as IEEE 754-2019 `minimum` and `maximum` do: a NaN element is the
answer, and `-0.0` is below `0.0`. `vec_eq` compares element by
element in the same way: a list holding a NaN equals no list, and
`[-0.0]` equals `[0.0]`.

A value that does not exist is `None` ([None Semantics](none_semantics.md),
"Nodes that answer None"): `vec_at` past the end, and `vec_min` and
`vec_max` of an empty list. A count of nothing is a real `0`, and
`vec_position` of a value not in the list is the list's length. Each
family is one definition, `list_nodes!` in
`polydat-nodes/src/vector_set.rs`, instantiated per carrier, and every
node runs its kit, in native code on the engines that have it.

A list of strings (`vec_str`, [Type System](type_system.md) §1.7.1)
has every family too, `<t>` = `str`: `vec_len_str`, `vec_at_str`,
`vec_min_str`, `vec_max_str`, `vec_contains_str`, `vec_position_str`,
`vec_count_below_str`, `vec_intersect_count_str`, `vec_set_eq_str`
and `vec_eq_str`, written beside `list_nodes!` since an element is a
shared string rather than a number. An element comes out as a `str`,
shared with the list, and the value `x` asked about is a `str`. Two
strings are equal when their bytes are and order by their bytes, as
Rust's `str` orders them (`"B"` is below `"a"`, and `"a"` below
`"ab"`), so `vec_min_str` and `vec_max_str` are the first and last in
that order and `vec_count_below_str` counts the strings before `x` in
it. No string is equal to nothing, so a list is set-equal to itself.
The `None` rules are the lanes': `vec_at_str` past the end, and
`vec_min_str` and `vec_max_str` of an empty list, are `None`, and each
runs its kit in native code, answering `None` through it as its
siblings do.

`body_column_<t>(body, column)` reads one column of a JSON result body
onto a wire of every vector carrier, and `body_column_str` reads a text
column onto a `vec_str` wire, the list of strings the `vec_*_str`
nodes read. A row set, a `{ "rows": [...] }` envelope and a single row
object are read alike. An integer column takes integers in the
carrier's range and text that parses as one; a float column takes
finite numbers and text that parses as one, narrowed to the nearest
value of the carrier and refused outside its finite range; a text
column takes strings only. The column is `None` for a body that is not
JSON or of no row shape, and when any row's value is absent, `null` or
not of the type, never a list short one entry; a body with no rows has
the empty column. There is no bool column, having no carrier;
`json_field` reads one row's value. `str_to_vec_f32(s)` puts
a JSON array of numbers onto a `vec_f32` wire, as `str_to_vec_f64`,
`str_to_vec_i32` and `str_to_vec_i64` do for theirs; each element is
the f32 nearest the f64 its text parses as. `str_to_vec_str(s)` puts a
JSON array of strings onto a `vec_str` wire, the text a `vec_str` is
written as, and fails by name on an element that is not a string.

The vector operations `vec_add`, `vec_scale`, `vec_norm`, `vec_dot`,
`vec_l2`, `vec_cosine` and `vec_distance` are each an f32 and an f64
form, `vec_add_f32` and `vec_add_f64` and so on, and the unsuffixed
name is an overload of the two (`polydat::dsl::registry::Overload`). A
call builds, among the forms its operands reach without narrowing, the
one agreeing with the most of their types, so an f64 vector is never
narrowed to f32 on the way in: `vec_scale(v, 2)` over a `vec_f64`
builds `vec_scale_f64` and widens the integer factor, and `vec_dot`
over a `vec_f64` and a `vec_f32` builds `vec_dot_f64` and widens the
`vec_f32`, exactly. Operands that reach both forms equally reach the
f32 form through the assembler's adapters, as they reached the name
before it had an f64 form: `vec_dot` over two `vec_i32` lists widens
them to f32. The
producers return a vector of their form's width and the distances an
`f64`. The f32 forms of `vec_add`, `vec_scale`, `vec_norm`, `vec_dot`,
`vec_l2` and `vec_cosine` have native lowerings; the f64 forms and both
`vec_distance` forms run their kits.

A host asks about the names as a program calls them.
`registry::lookup("vec_dot")` answers with the first form's signature,
whose parameters every form shares, and `registry::resolve_call` names
the form a call with given operand types builds.
`registry::lookup_registered` answers only for registered functions, so
it answers `None` for an overloaded name. `by_category()` lists the
registered forms, and `overloads_by_category()` lists the overloaded
names under their first form's category, so a listing of what a
program can call shows both. An overload whose first form names no
registered function, such as a host's misspelled registration, has no
category of its own: `lookup` answers `None` for it, and
`overloads_by_category()` lists it last, under `Uncategorised`, which
no registered function has and `#[polydat_node]` refuses.
`unlisted_overloads()` names those, and a host checks that it is
empty. A host submits an overload with `Overload::new(name, forms)`
and `OverloadForm::new(wires, func)`, both `const`.

`min` and `max` are variadic overloads (`Overload::variadic(name,
forms)`): each form lists one wire type, which every argument takes,
`min_u64` over `u64`, `min_i64` over `i64`, `min_f64` over `f64`, and
the same for `max`. A variadic overload resolves by its arguments'
family, the rule an operator follows
([polydat_grammar.md](polydat_grammar.md) §6.2), for a program's call
and a host's call by name alike (`Overload::resolve`, `resolve_call`
and `build_node` read the one rule): the form typed `u64` over unsigned
integers and `bool`s, `i64` over integers `i64` holds with one signed,
`f64` beside a float. A `u64` beside a signed integer and a 128-bit
integer are refused, in the words a program's call is refused with
(`` `min(u64, i64)` is over a u64 and an i64, and no integer type holds
every value of both ``), rather than widened to `f64`; `resolve` and
`resolve_call` answer a `Result` for it. A program's call also reads a
`u64` constant `i64` holds as signed, which a host's wire types cannot
say. A program's own module named `min` or `max` takes its calls, and
is typed as the module declares its output. Every form has a
native lowering: the unsigned and signed folds compare words, and the
`f64` folds are `fmin` and `fmax`, IEEE 754 `minimum` and `maximum`, as
the bodies are.

The first three answer the textbook quantity: `vec_dot` is `a·b`,
`vec_l2` is `|a − b|`, and `vec_cosine` is the similarity `cos θ`, `0.0`
when either operand has zero length. `vec_distance(metric, a, b)`
answers the quantity a dataset's ground truth stores, smaller being
closer: squared Euclidean for `EUCLIDEAN`, `1 − cos θ` for `COSINE`
(`1.0` for a zero-length operand), `−a·b` for `DOT_PRODUCT`, and
`Σ|aᵢ − bᵢ|` for `MANHATTAN`, accumulated in f64. The two families
differ on purpose, so a stored distance is compared with
`vec_distance`, never with `vec_l2` or `vec_cosine`. `metric` is a name
as `dataset_distance_function` returns it, and any other name fails
naming it. Together with `vec_at_f32` over a stored distance row,
`vec_distance` lets a host verify a ground-truth entry that differs from
a reference only by how a tie at the depth boundary was broken: the
entry is admissible when its recomputed distance equals the reference
row's last distance.

`metadata_ordinals_of(handle, value)` and
`predicate_ordinals_of(handle, value)` (feature `vectordata`) return,
as a `vec_i32` in ascending order, the base ordinals whose
`metadata_content` value is `value` and the query ordinals whose
`metadata_predicates` value is `value`. They take the handle and the
`i64` value that `metadata_count_of` and `predicate_count_of` take and
resolve the same facets, so a prebuffered handle, an opened facet
handle, and a source string all work, and each list's length is the
matching count. Each list is one linear read of the facet, computed
when its inputs change and kept by provenance until they change again,
as the counts are ([Runtime Model](runtime_model.md) §9.1).

### Host-registered nodes

The node registry is **open**. A host application registers additional nodes via
`inventory` to project its *own* runtime state — live controls, metric series, the
executing phase, the current cycle, and similar — into the DSL as named,
side-effect-free projections. polydat itself provides only the deterministic library;
nodes that read host runtime state live in (and are documented by)
the host, since they depend on host services polydat does not. The engine marks such
nodes nondeterministic so the constant-folder leaves them in place (their value changes per
pull by definition). A read-side projection is a context node; a writable value is a
control — neither is a template / env-var / global.

The registry builds every node through a **node factory**
(`polydat::dsl::factories::NodeFactory`): its `signatures` name the functions it
builds, its `validate` checks a call's constant arguments, and its `build` constructs
the node. `polydat::dsl::factory::build_node` finds the factory whose signatures list
the called name, applies each parameter's declared constraint, then the factory's
`validate`, then its `build`; the compiler calls nothing else to construct a node, on
any engine.

A host that needs more than `#[polydat_node]` offers registers a factory of its own,
in one of two forms, both linked at build time through `inventory`:

- a `NodeRegistration`, whose `build` function (`polydat::dsl::registry::NodeBuildFn`)
  is the body of the factory the registration is. This is the form `#[polydat_node]`
  emits. A builder that returns `None` for a variadic function it lists leaves the node
  to the signature's identity element or variadic constructor.
- a `FactoryRegistration { factory: &FACTORY }` naming a `'static` value of the host's
  own type that implements `NodeFactory`.

Either way the factory's `build` receives the node's name, wires, wire types, and
constant arguments, and first of all its **build context**.

A factory's signatures are built with `FuncSig::new(name, category, params)` and
`ParamSpec::new(name, slot_type)` (or `ParamSpec::wire(name)`), refined by their
`const` `with_` methods, so they can live in a `static`. Both structs are
`#[non_exhaustive]`: a field added in a later release arrives with its default and
breaks no host. A module that gives one name several typed forms submits an
`Overload` naming them, as the vector operations do.

#### Build context

The build context (`polydat::dsl::factory::BuildContext`) is what the compiler tells a
factory about the node it is building. It is a value handed to each call, so what it
says is exact however compiles nest and whichever thread runs them. It carries two
things.

- **The binding chain**, `bindings()`: every binding under construction when the
  node was built, outermost first. Each entry is the name of a node in the compiled
  graph. An argument that is itself a call compiles as an intermediate binding named
  after its enclosing one (`<binding>__anon_<n>`), and a module body's binding
  compiles under the call's prefix (`__<module>_<n>_<binding>`) beneath the binding
  that called the module. `binding()` is the innermost entry, the binding whose
  construction built the node, and is `None` for a node built outside any binding.
- **The resource scope**, `resources()`: the program tree's slot for the host's
  resource accessor, described below.

A factory that records attribution reads the chain when it builds the node:

| Source | `binding()` | `bindings()` |
|---|---|---|
| `rate_adj := control_set("rate", t)` | `rate_adj` | `[rate_adj]` |
| `x := f(control_set("rate", t))` | `x__anon_<n>` | `[x, x__anon_<n>]` |
| `y := m(t: cycle)`, where `m`'s body binds `adj := control_set("rate", t)` | `__m_<n>_adj` | `[y, __m_<n>_adj]` |

The counter in a compiler-given name belongs to the compile and changes when the
program does; the first entry of the chain is always a binding the author wrote. A
caller that builds a node directly with `build_node` passes a context of its own;
`BuildContext::default()` has no bindings and an empty resource scope, and
`BuildContext::with_binding(name)` has the one binding `name` and an empty resource
scope. A `#[polydat_node]` node reads its build context at construction, through a
setup that names `ctx` first (see "Shapes" under Registration).

#### Resources

A host node sometimes reads a live, host-owned resource, such as a database session,
addressed by the fingerprint of its configuration. The host implements
`polydat::ResourceAccessor`, whose one method looks a payload up by key; polydat
names no host type, so the payload is an `Arc<dyn Any + Send + Sync>` the node
downcasts to its own handle type.

The accessor belongs to a **program tree**, not to the process. A tree is a root
compile and everything built on its behalf: its `for` bodies on every engine,
subscopes built under any of its kernels, and every kernel created from or forked off
one of its programs. One `polydat::ResourceScope` serves the whole tree.

- The host hands the scope to the compile in `CompileOptions::resources`, with or
  without an accessor installed; a compile given none starts a tree with an empty
  scope.
- The host reaches the scope later through `Kernel::resources()` or
  `KernelProgram::resources()` and installs an accessor with `install`. A tree has
  one accessor for its life; a second `install` is refused and returns the accessor
  it was given.
- A node keeps a clone of `BuildContext::resources()` and calls `lookup(key)` when it
  evaluates. The lookup is synchronous and never blocks or connects; it returns
  `None` when the tree has no accessor or the accessor holds nothing under `key`.
- A program compiled on its own has a scope of its own. Binding one of its kernels
  under a kernel of the tree (`kernel::bind_under`, `ScopeModule::instantiate_under`)
  joins its scope to the tree's: while it has no accessor installed, its lookups
  resolve through the tree's, for every kernel of that program. An accessor installed
  once at the root therefore serves every image bound beneath it, and an image
  compiled with an accessor of its own keeps it. A scope joins one parent, the first
  it is bound under ([scope_model.md](scope_model.md) §4.1).

Two trees in one process have two scopes, so each sees its own accessor:

```rust
let a = CompileOptions::default().resources(ResourceScope::with_accessor(pool_a));
let b = CompileOptions::default().resources(ResourceScope::with_accessor(pool_b));
// A node in a kernel compiled with `a` reads pool_a; one compiled with `b` reads pool_b.
```

A node that reads a resource declares `Purity::Nondeterministic`, so the
constant-folder does not evaluate it at build, before the host has installed its
accessor.

### Parameter resolution and validation

The assertions (`assert_positive`, `assert_in_range`,
`assert_matches`, `assert_one_of`, `assert_defined`) and the resolver
`this_or` are ordinary pass-through nodes: each returns its input
unchanged when the condition holds, and an assertion panics with a
diagnostic otherwise. An assertion is named for what it does, stop the
run, so it is not read as a predicate: the predicate over the same
condition (a comparison, `vec_contains`, `regex_match`) answers a
`bool` a program branches on. A guard is kept as its own node, rather
than a predicate and a generic `assert`, because it carries the value
it checks: `rate := assert_positive(r)` names one value that is known
to hold, where a separate assertion would check one wire and leave the
program reading another. They operate on the same wires
everything else does, so an `assert_defined(...)` on a workload
parameter is the same mechanism as `assert_defined(...)` on an
externally written wire
or a runtime control. They stack: several can be applied to the same
value. A predicate is evaluated at the earliest time its input is
known — at compile time for a const-folded value, at scope init for
a parameter, at cycle time for a live read — and a violation is
reported the same way on all four engines. The interpreter and the closure
tier panic in the node's body; native code raises the same failure
through the longjmp path of [JIT Boundary](jit_boundary.md), where the
scalar assertions (`assert_positive`, `assert_in_range`,
`assert_one_of`) have native
lowerings and dedicated fail helpers. Every engine adds the node, its
outputs, and its inputs to the message through the shared failure
contract ([Engines](engines.md)).

A node's constant arguments are validated before the node exists. When
the factory builds a node (`build_node`), it first checks that every
constant argument is of its parameter's type: an integer literal for a
`u64`, a float literal or an integer an `f64` holds exactly for an
`f64` (the one widening), a string literal for a `str`, and `true` or
`false` for a `bool` (no number is a `bool`, polydat_grammar.md §2.6); a constant list takes elements of its element type. A
constant of another kind fails the build with
`bad constant <function>: <param> expects <type>, got <literal>`, as
`bad constant unfair_coin: p expects f64, got string "0.9"`, on every
engine and whether the constant was written in the call, reached the
node through a module's parameter, or was handed to `build_node` by a
host. Nothing after this check reads a constant of the wrong kind: the
`ConstArg` accessors (`as_u64`, `as_f64`, `as_bool`, `as_str`) answer
`None` for one, a validator reads its parameters with `const_or`, and a
`#[polydat_node]` is built from the typed value or not at all.

A constant parameter also takes a `const` binding, or any expression of
literals, library calls and such consts, whose value is known when the
program is built: the compiler replaces it by the literal of that value
before the factory sees it, so the factory checks it by kind, by
constraint and in `validate` exactly as it checks the literal, with the
same messages (`const z := 0` then `hash_range(x, z)` is
`bad constant hash_range: max must be non-zero`). A `bool` value is `1`
or `0` for a `bool` parameter and refused for any other
(`<param> expects u64, got bool true`). An expression whose value is
fixed only when the kernel is initialized (a `const` over an extern, an
extern with no default read directly, such as a `for` body's tuple
value) fills a state constant then: the node is
built from the value the kernel holds, once per distinct value per
program, and the factory checks it then exactly as it checks the
literal, failing `Kernel::init` with `KernelError::InitConstant` in the
same words (polydat_grammar.md §8, engines.md §3.7). A parameter the
node marks `#[poly_build("why")]` (`ParamSpec::build_only` for a
factory) takes only a value known when the program is built, and
refuses a later one saying why. An expression
whose value may change while the kernel lives is refused before the
factory runs, naming what it reads and why: `<function>: <param> takes
a value fixed for the kernel's life; `<expr>` reads the input `cycle`,
which changes every cycle`, and likewise for an extern with a default
read directly (`which a host may set at any time`), a binding that is not a `const`,
and a module call. Through a module the same holds for the caller's
consts and for the module body's own.

A parameter then declares one constraint with
`#[constraint(<variant>)]`, which names a variant of `ConstConstraint`
(`polydat-core/src/dsl/const_constraints.rs`). The factory checks every
constant argument against its parameter's constraint, then runs the
node's `validate` function, and only then constructs the node. A
violation fails the build with the message
`bad constant <function>: <error>`, where `<error>` is the variant's
error text below with `<param>` replaced by the parameter's name. The
constraint vocabulary is the following set, and every variant of the
enum has a row here:

| Constraint | Accepts | Error text |
|---|---|---|
| `RangeU64 { min, max }` | An integer `v` with `min <= v <= max`. | `<param> must be in [<min>, <max>], got <v>` |
| `RangeF64 { min, max }` | A float `v` with `min <= v <= max`; NaN is rejected. | `<param> must be in [<min>, <max>], got <v>` |
| `AllowedU64(set)` | An integer in the closed set, such as a radix in `[2, 8, 10, 16]`. | `<param> must be one of <set>, got <v>` |
| `NonZeroU64` | Any integer except zero, as a divisor or modulus needs. | `<param> must be non-zero` |
| `MinU64(min)` | An integer `v` with `v >= min`, a count with a floor, such as `is_stable`'s `min_samples >= 2`. | `<param> must be >= <min>, got <v>` |
| `NonEmptyStr` | A string with at least one character that is not whitespace. | `<param> must be non-empty` |
| `StrParser(f)` | A string the function `f: fn(&str) -> Result<(), String>` accepts, for a structured spec such as `"v1:w1;v2:w2"`. | `<param>: <message f returned>` |
| `PositiveFiniteF64` | A finite float greater than zero. | `<param> must be a positive finite f64, got <v>` |
| `FiniteF64` | Any float except NaN and the infinities. | `<param> must be a finite f64, got <v>` |

For example, `n_of` declares its denominator
`#[constraint(RangeU64 { min: 1, max: 65536 })] m: Const<u64>`, so
`n_of(cycle, 1, 0)` fails with
`bad constant n_of: m must be in [1, 65536], got 0`.

The same set constrains wire ports. A `#[constraint(...)]` on a wire
argument lands on the node's input port, and under `strict_values` the
compiler inserts an `AssertValue` node in front of every constrained
port whose source it cannot prove satisfies the constraint
([Graph Compiler](graph_compiler.md) §2, "Strict-wire assertions"). The
assertion checks each value as it arrives with the same variant, and a
violation panics with `<assertion>: <error>`, where `<param>` reads
`value` and `<assertion>` is the node's name, such as
`assert_u64_range`.

A rule that relates a wire to the node's constants, or two wires, is no
one port's constraint. A node states it in
`PolydatNode::check_constant_inputs` (`#[polydat_node(constant_inputs =
<path>)]`, a `fn(&Node, &dyn Fn(usize) -> Option<Value>) -> Result<(),
ConstantInputRefusal>`): once a node's wires are resolved, the
assembler asks it of the node with the value of each wire input that is
a compile-time constant, and refuses the call, on every engine and in
every scope, in the words a port constraint's refusal uses: `port
'<port>' of <call> must be <what the refusal says>, but its source is
the constant <value>: the call has no answer for any input`, `<call>`
the binding's target and the function (`'p' (stability_profile)`) or
the call at its position (`` `stability_profile(…)` at line 2, col 7 ``)
([graph_compiler.md](graph_compiler.md) §2.3). A wire whose value is known only when the program runs is the
node's to answer for, as `None` where it has no answer.
`stability_profile` states its scales' order, its buckets against an
element scale, and its timestamps against its unit and its samples so
(below).

<a id="partition-values"></a>
### Partition values

`Partition` and `PartitionList` values are passed on wires as
`Value::Ext` reflected values (`iteration/cursor_partition.rs`).
Workload code reads and derives them with the partition nodes in
`polydat-nodes/src/partition.rs`, which run on all four engines through the slot kit's `Ext<T>`
shape, which native code calls in place. The partition
value is effectively-const for a scope activation, so each eval
reduces to constant arithmetic. The partition grammar and the axioms
behind the nodes are in [Cursor Partitions](cursor_partitions.md);
the nodes are listed in the [node reference](../reference/nodes.md).

---

## Registration

Library nodes are authored via the `#[polydat_node]`
attribute macro and self-register through the `inventory`
crate at link time. The macro is the SOLE authoring path for
workload-callable library nodes; every recognised shape is in the
table below, and a new node uses one of them.

```rust
// Scalar — body returns the output value; macro reads
// `category` + `purity` / `commutativity` per attribute.
#[polydat_node(category = Hashing)]
fn hash(input: u64) -> u64 {
    splitmix64_u64(input)
}

// Const arg — `Const<T>` wraps a workload-supplied literal.
#[polydat_node(category = Arithmetic)]
fn r#mod(input: u64, modulus: Const<u64>) -> u64 {
    input % modulus.0
}
```

The macro reads everything from the function signature. Per-argument
metadata comes from the `Wire` trait's consts (`PORT`, `RESOLVER`,
`WIRE_COST`), so a carrier argument needs no attribute;
marker wrappers and borrow shapes cover every other kind. Cross-crate
registration works identically: a host crate declares
`#[polydat_node]` functions in its own source and its nodes appear in
the Polydat registry at link time.

A family of nodes that differ only in the carrier they read, named
`<family>_<t>`, is one definition: a `macro_rules!` that writes one
`#[polydat_node]` function per carrier through `paste`, with the
function name pasted from the family and the carrier, and its first
doc line written as `#[doc = "…" $t "…"]`, which `paste` joins into
one literal, so each node registers a description that names it. The
body calls a helper generic over the element type, so the behavior is
written once. `list_nodes!` (`polydat-nodes/src/vector_set.rs`),
`body_column_nodes!` (`polydat-core/src/library/json.rs`) and the
conversion adapters (`polydat-core/src/library/polyfill_complete.rs`)
are written this way.

### Shapes

**Argument kinds** (`crates/polydat-derive/src/lib.rs`, `ArgKind` and
the kit plans):

| Argument | Meaning |
|---|---|
| `T` where `T: Wire` | A carrier: `u64`, `i64`, `f64`, `bool`, the narrow widths, `u128`/`i128`, the `Reg*` register views, `String`/`Arc<str>`, and every other type with a `Wire` impl. `<T as Wire>::PORT` is the port type. |
| `&str`, `&[u8]`, `&serde_json::Value`, `&[f32]` and the other typed slices | Borrow shapes: the body borrows the value for the call. |
| `Arc<[u8]>` / `Vec<u8>`, `Arc<serde_json::Value>`, `SliceArc<T>` / `Vec<T>`, `Handle` | Owned wrapper wires for bytes, JSON, vectors, and opaque handles. |
| `Const<T>` (`u64`, `f64`, `bool`, `&str`) | A workload-supplied literal, fixed at construction. |
| `Const<&[C]>` | A trailing list of literals (`Arity::VariadicConsts`), collected from the tail of the const arguments. The list is built once at construction and the body borrows it, as `Const<&str>` borrows a string literal. Prefer this form. |
| `Const<Vec<C>>` | The same list, handed to the body as an owned clone. Accepted; it allocates once per evaluation for a list that never changes after construction, so write `Const<&[C]>` unless the body genuinely needs to own the elements. |
| `#[poly_const(path, from = arg)] name: &T` | Setup state computed once at construction by `path(arg)` from a const; `from = ()` names a session-static value that is not a function of the consts. |
| `#[poly_const(path, from = (ctx, arg))] name: &T` | Setup state computed once at construction by `path(ctx, arg)`, where `ctx` is the node's `&BuildContext` (rule 7). |
| `Value` | A polymorphic wire whose port type is resolved at construction; with a `Value` return the output type is `SameAsInput`. A `Value` argument a `Value` return does not hand on is an untyped reader (`Port::untyped_reader`): an `f32` or `f16` reaches it widened to `f64` ([Type System](type_system.md) §2.3). |
| `DeclaredValue` | The same polymorphic wire, handed to the body with the port type the node was built with for it (`derive_support::DeclaredValue`: `value()`, `into_value()`, `declared_type()`, `port_type()`, `to_display_string()`, `to_json_value()`, and a `Debug` form by that type). Its port is never an untyped reader, so the body reads the value as its type carries it, an `f32` as its bit pattern, and decodes it by the declared type: `type_of`, `debug_repr`, `inspect` and the `log_*` nodes. `same_type(...)` may name it, and the first one is what a `Value` return hands on. |
| `&[DeclaredValue]` | A variadic list of such wires, each element handed to the body with the type of the wire that feeds it (the node keeps the types it was built with, so it has no arity-only constructor). It is the node's only wire argument. `to_json_value()` and `to_display_string()` write a narrow float at its own width: `printf`, `str_concat`, `json_array`, `json_object` and `emit_row`. |
| `&[T]` (one argument), two `&[T]` arguments | A variadic wire list (`Arity::VariadicWires`), or split halves; element types `&str`, `String`, `Value`. |
| `Variadic<'_, u64>`, `Variadic<'_, bool>`, `Variadic<'_, i64>`, `Variadic<'_, f64>` | A variadic wire list of unsigned or signed integers, truth values or floats, one port per argument, which the body reads as a slice (`derive_support::Variadic`, `Deref<Target = [T]>`). The wrapper is the spelling because `&[u64]`, `&[bool]`, `&[i64]` and `&[f64]` are the `vec_u64`, `vec_bool`, `vec_i64` and `vec_f64` list wires. A compiled step hands a `u64`, `i64` or `f64` body the slot words themselves, read as the element in place (the words, `derive_support::words_as_i64`, `words_as_f64`): no list is built per call, on the closure tier (its `compiled_u64` closure) or in the kit. `sum_u64`, `min_u64`, `min_i64` and `min_f64` are written so. |
| `#[poly_function("fn(T, …) -> T")] f: Const<&NodeFunction>` | A constant parameter that also takes a function of that type ([module_system.md](module_system.md) §8.2, `ParamSpec::function`): the compiler compiles the function the call passes with the program, and the body calls it, `f.function()` then `CompiledFunction::call(&[args])`; a string literal there is a name (`NodeFunction::name`) the node reads itself. `stability_profile`'s `reducer` is written so. |
| `Option<T>` | A carrier that may be `None` on the interpreter; a compiled slot never carries `None`, so the closure reads `Some` and the kernel's `None` mask skips the step (see [Compiled By-Reference Slots](compiled_handles.md) §5). |
| `Ext<T>` | A host-defined value carried opaquely as `Value::Ext`. |
| `Config<T>` | A carrier declared a configuration wire (`WIRE_COST = Config`). |
| `Resolved<R, T>` | A value supplied by the default resolver `R` (`FuncSig.default_resolver`, read from `Wire::RESOLVER`) when the workload names none: a `Str` wire into the port compiles to the resolver call ([Type System](type_system.md#source-string-resolution) §1.8). |

A wire argument may declare `#[poly_default(<literal>)]`: a number, a
string, `true` or `false`, or a list of them (`[]`). A call that leaves
the wire out compiles the literal in its place, wherever the wire is
among the parameters, so the node always has the wire
(`ParamSpec::wire_default`); `stability_profile`'s `timestamps` is
`#[poly_default([])] timestamps: &[i64]`. A default that is not such a
literal is refused when the crate compiles.

**Return shapes:** a single `T: Wire`; a tuple with
`output_names(...)` naming each element, where a member `Option<T>` over
a one-slot carrier is `None` on its own output alone (a node with one
declares `may_answer_none`, and its kit says no `None`, so every engine
that keeps one evaluates it over typed values, and pure native runs its
members kit, answering a `None` member where `has_value` or
`default_or` reads it and failing by the member's name where anything
else does); `Value` (polymorphic);
`DynamicOutputs<T>` (one output port per element, the count fixed at
construction from the node's one `Const<Vec<C>>` argument);
`Result<T, E>` (a fallible body over const arguments
only, run once at construction, whose cached value every evaluation
returns).

**Shape rules.** The macro reads seven rules from a signature. It
refuses a signature that breaks one with a compile error naming the
argument, and each refusal has a case under `tests/ui/fail/`.

1. **None acceptance.** An `Option<T>` or `Value` argument marks the
   node as accepting None inputs (`accepts_none_inputs`), so the
   kernel hands a `None` to the body rather than skipping the step.
   `fn this_or(primary: Option<u64>, default: u64) -> u64` receives
   `primary = None` and returns `default`.
2. **Wire variadics.** A node declares at most two `&[T]` arguments.
   One is a variadic wire list. Two are split halves: the call writes
   one list, its first half binds to the first argument and its second
   half to the second, and `variadic_min` counts pairs, so the
   registry's `min_wires` is twice it. The build refuses a call with
   fewer than `variadic_min`, naming the function, the minimum and the
   count: every form of `min` and `max` declares `variadic_min = 1`,
   since the least or greatest of no values does not exist, and
   `min()` is refused.
   `fn pick(selectors: &[bool], values: &[Value]) -> Value` with
   `variadic_min = 1` takes `pick(b0, b1, v0, v1)` and needs at least
   two wires.
3. **Const lists.** A `Const<&[C]>` or `Const<Vec<C>>` argument is a
   const variadic (`Arity::VariadicConsts`) that takes the tail of the
   constant arguments. A node has at most one, no scalar `Const<T>`
   follows it, and it cannot appear with a `&[T]` wire variadic,
   because a node's arity is one variadic kind.
   `fn assert_one_of(input: u64, allowed: Const<&[u64]>) -> u64` takes
   `assert_one_of(cycle, 3, 5, 8)`.
4. **Multi-source setup.** `#[poly_const(path, from = (a, b, c))]`
   computes the setup once at construction as `path(a, b, c)`, and
   every name in the tuple is a `Const` argument of the same function.
   `csv_field` declares
   `#[poly_const(read_csv_column, from = (filename, column))] values:
   &Vec<String>`, so the column is read once from its two constants.
5. **Decomposition.** `decompose = path` emits the node's
   `FusedNode::decomposed` as a call to `path(&self)`, which returns
   the graph of nodes the fused form stands for. `weighted_pick`
   declares `decompose = weighted_pick_decompose`, which rebuilds it
   as the equivalent `weighted_u64`.
6. **Extraction.** An owned argument is read through `Wire::extract`,
   which panics on a value its port type does not carry. The
   compiler's typing routes only values of a port's type to that
   port, so the panic is an internal invariant that a typed program
   never reaches. Its message names the argument's Rust type, the port
   type, and the type received, and the engine's failure report adds
   the node's name ([Engines](engines.md) §3.4), as in
   ``Wire<String>::extract: expected str, got u64; … ↳ in 'x'
   (<node>) ``.
7. **Build context at setup.** A setup whose `from` list names `ctx`
   first receives the node's `&BuildContext` (see "Host-registered
   nodes") as its function's first argument, before the named consts:
   `from = ctx` calls `path(ctx)`, and `from = (ctx, a)` calls
   `path(ctx, a)`. The node keeps what the function returns, such as
   its binding or a clone of its tree's resource scope, and the body
   reads it on every evaluation; the body itself takes no context. The
   generated `new()` takes the context as its first parameter, and the
   slot kit clones the kept value, so its type implements `Clone`. The
   macro refuses a `BuildContext` argument outside a setup, `ctx`
   anywhere but first in a `from` list, and an argument named `ctx`
   beside such a setup.

   A node modeled on a host's `control_set` keeps the binding that
   built it, to attribute the control it sets:

   ```rust
   #[derive(Clone)]
   pub struct ControlOrigin { binding: String }

   impl ControlOrigin {
       fn capture(ctx: &BuildContext) -> Self {
           Self { binding: ctx.binding().unwrap_or_default().to_string() }
       }
   }

   #[polydat_node(category = Context)]
   fn control_set(
       name: Const<&str>,
       value: f64,
       #[poly_const(ControlOrigin::capture, from = ctx)] origin: &ControlOrigin,
   ) -> f64 {
       // `rate_adj := control_set("rate", t)` sets `rate` attributed to `rate_adj`.
       set_control(name.0, value, &origin.binding);
       value
   }
   ```

   A node modeled on a host's `cql_session` keeps its key and its
   tree's resource scope, and looks the session up when it evaluates:

   ```rust
   #[derive(Clone)]
   pub struct SessionRef { key: String, resources: ResourceScope }

   impl SessionRef {
       fn capture(ctx: &BuildContext, key: &str) -> Self {
           Self { key: key.to_string(), resources: ctx.resources().clone() }
       }
   }

   #[polydat_node(category = Context, purity = Nondeterministic("reads a live host session"))]
   fn cql_session(
       key: Const<&str>,
       #[poly_const(SessionRef::capture, from = (ctx, key))] session: &SessionRef,
   ) -> Arc<CqlSessionHandle> {
       session
           .resources
           .lookup(&session.key)
           .and_then(|p| p.downcast::<CqlSessionHandle>().ok())
           .expect("the host attached the session before the run")
   }
   ```

**Attributes.** Registration: `category = <FuncCategory>` (required),
`struct_name = <Ident>`. Semantics:
`purity = <Purity>`, `identity = <expr>`, `commutativity =
<Commutativity>`, `variadic_min = <int>`. Shapes: `output_names(...)`,
`same_type(a, b, ...)`, which declares the named `Value` arguments of
one type, the first one's: a later one's port is declared with it, so
the assembler adapts a wire of another type or refuses it
(`default_or`'s fallback is of its value's type).
Engines: `compiled_u64 = <path>`,
`compiled_slot = <path>`, `compiled_members = <path>`, `state = <path>`,
`jit_constants = <path>`,
`decompose = <path>`, `simd = "<node>"`, `simd_total`. Validation:
`validate = <path>`, a
`fn(&str, &[ConstArg]) -> Result<(), String>` the factory calls with
the node's constant arguments after every per-parameter constraint has
passed, for a rule that relates two of them — `n_of`'s `n <= m`, or
`assert_in_range`'s `lo <= hi`; and `constant_inputs = <path>`, the
node's rule over the wire inputs the build knows ("Parameter resolution
and validation"). Per argument: `#[constraint(...)]` on a wire
argument, `#[poly_default(...)]` on a const argument or, as a literal, on
a wire argument, and `#[poly_const(...)]` as above.

A rule over constants belongs in one of those two places rather than
in the body. A body assertion runs only on the engines that run the
body: a native lowering does not run it, so under native code an
assertion such as `n_of`'s `n <= m` never fires and the program builds
and returns a value instead. The factory reads both forms when it
constructs the node, so they hold on all four engines (the interpreter,
the closure tier, native, and pure native) and report the error against
the program that wrote the literal rather than at a later cycle.

### The kit each shape yields

Every node runs on the interpreter through the macro's `eval`. Its
form on the compiled engines is derived from the signature, in this
order:

- **The u64 kit** (`compiled_u64`) covers a node whose every argument
  and return is an immediate: carriers, consts, and a variadic of
  whole words (`&[u64]`, `Variadic<'_, i64>`, `Variadic<'_, f64>`),
  read in place from the slots; a tuple return of such elements; no
  setup argument; not fallible. The slot kit reads such a variadic in
  place as well, and copies only a `bool` or string variadic into a
  list per call.
- **The slot kit** (`compiled_slot(wire_types)`) covers every other
  node whose shape it can read: carriers of one or two slots, typed
  slices, `&str` or owned strings, `&[u8]` or owned byte strings, JSON
  ports, `Ext<T>`, an `Arc<T>` on a `Handle` port and any other value
  that rides whole (a handle, a dataset value), `Value`, variadics
  (split included), `Option<T>` over a carrier, `Config<T>` over a
  carrier or an owned string or byte string, consts, const lists, and
  setups; a return of a carrier, a vector, a string, a byte string,
  JSON, `Ext`, a handle or dataset value, `Value`, or a tuple of
  these. It declares one scratch entry per by-reference output, and
  its bodies hold the `Ref2` dereferences the S-axioms of [JIT
  Boundary](jit_boundary.md) govern; its contracts with the kernel are
  in [Compiled By-Reference Slots](compiled_handles.md) §5.
- **A fallible body** runs once at construction; the kit its return
  shape names replays the cached value every run.
- **Outside every kit:** `DynamicOutputs<T>`. Such a node runs on the
  interpreter only.

**Overrides.** `compiled_u64 = <path>` makes the macro emit
`compiled_u64(&self)` as `Some(<path>(self))`, with `<path>:
fn(&Node) -> CompiledU64Op`; it exists for a closure that needs
setup-derived state the shape kits do not capture (a cycle walk's
half-bits, a mixed radix's table). `compiled_slot = <path>` makes
the macro emit `compiled_slot(&self, wire_types)` as
`Some(<path>(self, wire_types))`, with `<path>: fn(&Node,
&[PortType]) -> CompiledSlotKit`; it exists for a node whose closure
must read its slots as borrowed views rather than as owned body
arguments, or that keeps state of its own in its scratch — the string
constant (`const_str_compiled`), the tile renderer, and
`dynamic_weighted_select` are the users. `state = <path>` names a module with
`layout(&Node) -> Vec<ScratchElem>` and `eval(&Node, &mut
[ScratchBuf], &[Value], &mut [Value])`, the node's per-state storage
and its interpreter evaluation over it (`PolydatNode::scratch_layout`
and `eval_in`); a `ScratchElem::State` entry holds whatever the node
types for itself, filled on first use and empty in a clone, which is
where a memo of the node's last derivation belongs
(`dynamic_weighted_select` is the user). `compiled_members = <path>`
makes the macro emit `compiled_slot_members(&self, wire_types,
engine)` as `Some(<path>(self, wire_types, engine))`, with `<path>:
fn(&Node, &[PortType], Engine) -> CompiledMembersKit`: the kit of a node
that may answer `None` on some outputs alone, which no `SlotOp` can say.
Its closure writes the outputs that have a value over the slots and the
same scratch entries the node's slot kit declares, and flags each output
whose answer is `None`; a compiled step, which evaluates such a node
over typed values on every run (engines.md §3.3), runs it in place of
`eval` when every input has a value, so nothing is decoded into a
`Value` and the lists are written into storage the step keeps.
`stability_profile` is the user, with a slot kit of its own for pure
native, which fails by the node's name where a member is `None`.
`jit_constants = <path>` supplies the constants a
native lowering bakes, in the order that lowering reads them. An
override wins over eligibility.

### Where a native form lives

A node's closure form is declared by its shape and emitted by the
macro; its native form is not. Native lowerings are matched by node
name in the classifier (`classify_node` and `classify_node_typed` in
`polydat-core/src/compile/jit/codegen.rs`): each arm names a `JitOp`, reads the
node's `jit_constants()` positionally, and, for a node whose body
dispatches on `Value` variants, decides by the types of its wires. A
node with no arm runs its kit from native code through the slot-call
helper ([Compiled By-Reference Slots](compiled_handles.md) §6), a
nondeterministic node or a side channel in a segment of its own on the
P3 kernel. The macro emits `jit_constants` in declaration order
for a node the u64 kit covers; a node whose lowering reads its
constants in another order supplies `jit_constants = <path>`.

The tile hole encoder, `tile_encode`, is a library node covered by the
slot kit. The renderer encodes each hole at its position in the
skeleton ([Polytile](polytile.md) §7), and the compiler emits no
encoder of its own. `tile_encode` is also callable as a node.

### Carve-outs from the canonical path

Hand-written `impl PolydatNode for X` blocks exist only where the
node cannot be expressed as a function of typed arguments. The
hand-written-impl invariant test holds the allowlist of these impls;
any new hand-written impl under `polydat-nodes/src/**` or
`polydat-core/src/library/**`
outside it fails that test. The families outside the attribute, and
why:

- **Compiler-synthesised nodes dispatched on a runtime port type or
  constraint** — `PortPassthrough`, `ConstHandle`, `ConstExt`
  (`polydat-core/src/library/identity.rs`), `AssertType`, `AssertValue`
  (`polydat-core/src/library/assertions.rs`). The macro fixes a node's port types from
  its signature; these take theirs from the value or wire the compiler
  is synthesising for, and are not DSL-callable.
- **The node a `fold` lowers to** — `FoldNode`
  (`polydat-core/src/library/fold.rs`). Its outputs are the
  accumulator's members and its inputs the starting accumulator's, the
  names its comprehension reads and the wires its body reads, which
  only the lowering of the `fold` knows; it is not DSL-callable by
  name ([Comprehension Forms](comprehension_forms.md) §9.5.5).
- **Rust-internal composition primitives** — `LutSample`
  (`polydat-nodes/src/sampling/lut.rs`), the primitive behind the `dist_*` family, which
  has no DSL surface of its own; the `dist_*` functions are the
  workload-callable wrappers.

The test reads every line, including lines inside a `macro_rules!`
body, so a macro that generates hand-written impls fails it the same
way a literal impl does. The dataset accessor nodes in `vectors.rs`
are attribute nodes: each declares its dataset facet in its handle
argument's type, which is also where its auto-resolver comes from, so
the facet is stated once rather than in both the signature and the
body.

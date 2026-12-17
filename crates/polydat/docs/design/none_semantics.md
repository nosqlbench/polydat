---
type: specification
title: None Semantics
timestamp: 2026-09-27
description: How Value::None flows through the kernel and the language, including the conditional-shadow const rule.
tags: [runtime, language, types]
---

# None Semantics

This document specifies how `Value::None` flows through the kernel
and the language surface: the None rule at the language level, the
three rules that apply it at interpolation, default, and render sites,
and the conditional-shadow compilation rule for `const`. It gives the
mechanism behind three axiom-level statements: T1 (typed return) in
[composition_substrate.md](composition_substrate.md), where None is the
canonical "absent" sentinel of the `Value` enum; D1 in
[runtime_model.md](runtime_model.md), under which a typed return of
None never silently becomes a string; and G1 (auto-extern) in
[polydat_grammar.md §18](polydat_grammar.md#sec-gaxioms), through the
conditional-shadow `const` compilation rule below. This document is
normative for the implemented language and runtime surfaces.

**Related specifications.** [Scope Model](scope_model.md) (the scope
chain, visibility rules, and the two-tier lookup this document relies
on); [Wire Materialization](wire_materialization.md) (the cross-scope
read invariant, which conditional-shadow `const` extends).

## Motivation

`Value::None` is the canonical "absent" sentinel of the `Value` enum.
The kernel's name-resolution chokepoints (`get_constant`, `lookup` in
`kernel/state.rs`) treat a `Value::None` output as "not present in
this scope" and fall through to the next tier. The language surface
follows the same discipline: string-literal interpolation in source
code and bind-point substitution at op-template render time must not
coerce `None` into `Str("")` or into the literal text `"None"` (Debug
formatting). Either coercion conflates **absent** with
**present-but-empty**, a type error whose symptom is corrupted bytes at
a wire-protocol boundary, where an empty field is a real value that a
remote system stores and returns.

The contract is that ordinary nodes propagate `Value::None` unless
their metadata declares `accepts_none_inputs()`, and that rendering
boundaries never coerce absence silently. This is
**None-propagation**, the pattern SQL uses for NULL
(`NULL || 'foo'` → NULL) and Rust uses for `Option`'s `?` operator:
absence propagates, and interpolating it into a string yields no
string at all.

## Three orthogonal rules

The discipline consists of three rules, each applied at a different
site. Each rule is independently necessary, and together they give
the `set:` desugar (and any other "shadow if present" pattern) its
behavior.

### Rule 1 — String interpolation propagates None

A source-level string literal containing one or more `{X_i}`
placeholders desugars (via `parse_interpolated_string` in
`polydat-grammar/src/parser.rs`) to a `printf(fmt, X_1, ..., X_n)` call. The
`Printf` node's `eval` applies:

> If any input holds `Value::None`, the output is `Value::None`.
> Otherwise the output is the formatted `Value::Str(...)`.

This is Rule 1 itself, applied by the kernel before the node runs:
`Printf` does not accept `None` inputs, so an input no placeholder
references (unusual but permitted by the variadic signature)
propagates `None` like any other.

The consequence through `const` is:

```
const X := "{Y}"            // Y is an extern with no value (read as Value::None)
   ↓
   at initialization, __init_X = printf("{}", Y) → Value::None   // Rule 1
   ↓
   X's own value is None → initialization takes the fallback,
   the input slot X that the binder filled from the enclosing scope
   ↓
   __const_X holds that value (None when the enclosing scope has no X)
   ↓
   X reads __const_X
```

`printf` never renders `Value::None` through its debug
representation. Doing so would create the real string `"None"`, which
`get_constant` would return and which would incorrectly shadow an
outer binding for `X`.

Rule 1 applies to every node, not only `printf`, on the interpreter
(P1), the closure tier (P2), and native (P3). The interpreter's
`EngineCore::eval_node` checks each node before invoking it. The
closure tier and the hybrid kernel of P3 keep a None mask over the
slot buffer, and a step whose node does not accept None marks every
output None without running when any input is None. A step whose node
does accept None cannot hand one to its closure, which reads slot bits
alone, so when an input is None it evaluates the node over typed
values, the evaluation the interpreter runs, and writes the answers
back to its slots; with no None present it runs its closure.

Native code never carries a None. The interpreter's native-cone
extraction admits a None-tolerant node into a cone only when no None
can arrive at it as the program is built: every input is an intra-cone
wire, a coordinate, or a literal constant, and the node is not
downstream of an extern with no value at build. P3's segments admit
one by the same rule, and on P3 a step downstream of an extern unset
at build is a closure step. A None can still arrive on the boundary of
a cone or a segment already formed, when a host clears an extern after
the build. A run with a None on its boundary does not run its native
code:

- A run whose members all follow Rule 1 answers None on every output.
  No member runs.
- A run with a member that accepts None evaluates its members one by
  one over typed values, in order. A member that does not accept None
  and has one among its inputs answers None, and every other member
  runs its own evaluation, so `default_or` gives its fallback and
  `to_json` writes `null` exactly as they do un-fused. A cone does
  this over the `Value`s the interpreter hands it, and a P3 segment
  over its slots, writing each member's outputs and their None mask
  where its native code would have written them
  ([engines.md](engines.md) §3.3).

Once the extern has a value again the run runs its native code.
`Kernel::pull` returns `None` for a slot that holds None on the
interpreter, the closure tier, and native.

A `None` also enters where a node answers one for inputs that all have
a value, because the value it reads does not exist (below, "Nodes that
answer None"). Such a node's kit says so: its closure returns `false`
for a `None` (`SlotOp::MayAnswerNone`), so the node runs in native code
like any other, in a cone and in a segment, and as a closure step. A
closure step writes the `None` into the mask. A native run leaves at
the member that answered it, and the members after it are evaluated
one by one over typed values, as for a cleared extern above, so each
answers as it does un-fused. A cone or a segment that reads such a
node across its boundary does the same for its `None`, since it need
not reach every member. While no node's last answer is `None` and no
extern is unset, the kernel's steps run on their none-free path and
the mask costs nothing ([engines.md](engines.md) §3.3). A
compile-constant step is folded through its node's `eval` on every
engine ([engines.md](engines.md) §3.1), so a constant is `None` exactly
when `eval` answers `None` for it, whatever the node's compiled form
would write, and keeps it: a kernel the program creates starts with
that `None` in its mask, and a later build of the same source takes it
from the source's fold record. Pure native keeps no `None` mask: a
node's `None` that only `has_value` and `default_or` read (through any
copies, a record's or a module's member among them) is answered as on
every other engine, from a presence slot the node's step writes beside
its value; a `None` no step and no host reads is observed by nothing;
a host's read of a listed output that copies one fails naming the
output, and no other read does; and a `None` any other step reads fails
the run by name, as a read of an unset extern does below
([engines.md](engines.md) §3.3, "Pure native and a node's `None`"). A
constant that is `None` refuses the program when it is built, naming
the node, where a step a run runs or the host could read it.

A kernel a program creates (`create_kernel`) starts with the program's
`None`s: an extern with a default holds it and is not `None`, and one
without holds `None`, whatever the kernel that became the program was
set to. The closure tier and native rebuild the mask of the created
kernel from its externs, as the build seeds it.

A comprehension applies the rule to the names its clause sources and
filter predicates read ([comprehension_forms.md](comprehension_forms.md)
§5 V3, §10.9.1). A name bound nowhere is refused at compile; a name
bound to None reads None, and so does the name a composed placeholder
composes to when nothing binds it. A source that reads None yields
nothing, and a predicate that reads None for a tuple is None and keeps
no tuple, on every surface and every engine.

Pure native has no closures to hold a None, so it refuses a pull
whose output depends on an unset input, naming the extern, where the
other three engines would return `None` for that output
([engines.md](engines.md) §3.3). A pull of an output that reads no
unset input is served as on the other engines: after `mode` is
cleared, pulling an output that never reads `mode` returns its value,
and pulling one that reads `mode` is refused. The check exempts the
slots only initialization reads, a const's slot and the fallback
input a const reads, and exempts a `shared` register with a computed
start only until initialization seeds it; after that the register
counts like any other extern. Initialization on pure native refuses a
const whose value is None (`KernelError::Refused`). A const whose
expression reads an unset extern does not get that far there: the
pull of its expression is itself refused, and initialization reports
that as `KernelError::ConstInit`, naming the const and the extern.
Opening a traversal is not a pull of such an input: a source or a
predicate that reads an input holding no value reads it as `None`,
without pulling the output that exposes it, so `for n in names` over an
unset `names` yields no tuple on pure native as on the other three
engines ([engines.md](engines.md) §3.6).

### Rule 2 — Defaults are explicit expressions

`{X}` is the only interpolation bind-point form. If `X` is absent,
Rule 1 propagates `None`. The grammar does not define `{X?}` or
`{X ?? Y}`.

An author who requires a fallback uses an explicit None-aware node
such as `default_or(X, fallback)` in the expression graph and then
interpolates that binding. Empty-string substitution is therefore an
authored value, never an implicit rendering rule.

The fallback is of `X`'s type, since `default_or` answers one or the
other on an output of `X`'s type. Its port is declared with that type,
so a literal fallback is a value of `X`'s type where it is one
([polydat_grammar.md](polydat_grammar.md) §8): over an `f64` extern
`rate` with no value, `default_or(rate, 1)` is `1.0`; over an `i64`,
`default_or(i, 0)` and `default_or(i, -1)` are the `i64` `0` and `-1`;
over a `u8`, `default_or(n, 7)` is the `u8` `7`; over a `bool`,
`default_or(b, true)` is `true`. A fallback of another kind reaches the
port as any wire reaches a typed port ([type_system.md](type_system.md)
§6.1): the assembler inserts the catalog's adapter, and refuses the
program with `AssemblyError::TypeMismatch` when the catalog has none,
on every engine. Over a `str`, `default_or(s, 5)` is `"5"`;
`default_or(rate, "x")` does not build, and neither does
`default_or(b, 1)` over a `bool`, since no number is a `bool`
(polydat_grammar.md §2.6).

A node's typed evaluation on a compiled engine (Rule 1, `NonePath`)
writes each answer by its output port's declared type, as the build
seeds a folded value: an `f64` port takes an `f64` and nothing else.
A node that answers a value of another type than its port declares
fails, attributed to the node as any failure is
([engines.md](engines.md) §3.4), and no bits of one type are written
into a slot of another.

### Rule 3 — Op-template render refuses silent None

`Value::to_display_strict` lives in `polydat-core/src/ast.rs` and returns
`Option<String>`: `None` for `Value::None` and `Some(text)` otherwise.
Any host wire renderer must use this strict primitive and report an
explicit error naming the bind point when it returns `None`. Calling
`to_display_string`, which renders the literal text `"None"`, does not
satisfy the op-template rendering contract.

The render path is the wire-protocol boundary. Bytes rendered there
are sent to a remote system, where an empty field is a real value that
the system stores and returns, so absence must not render as an empty
field. `to_display_string` is the lossy form, for a log or a
diagnostic where empty is acceptable; a render site uses the strict
form.

Structural omission of an op-template segment is not a bind-point
operation. The host must construct or select the complete segment
explicitly before rendering.

## Nodes that answer None

A value that does not exist is `None`, never a value made up for it. A
`0`, `0.0`, `""` or `[]` is a real value that a comparison finds equal
to another real one, so a check over a made-up value passes for data
that never arrived. A count or a sum of nothing is a real `0`, and is
answered as one. These library nodes answer `None` for inputs that all
have a value, and declare it
([`may_answer_none`](../../../polydat-core/src/ast.rs); a
`#[polydat_node]` body that returns `Option<T>`):

| Node | `None` when |
|---|---|
| `vec_at_i8`, `vec_at_i16`, `vec_at_i32`, `vec_at_i64`, `vec_at_f16`, `vec_at_f32`, `vec_at_f64`, `vec_at_str` | the index is past the end; an empty string at the index is a string, not `None` |
| `vec_min_<t>`, `vec_max_<t>`, for every carrier `<t>` and `str` | the list is empty; over a float list, a NaN element is the answer, not `None` |
| `vec_mean_<t>`, for every numeric carrier `<t>` | the list is empty |
| `vec_variance_<t>`, for every numeric carrier `<t>` | the list holds fewer than two elements |
| `vec_sum_i8`, `vec_sum_i16`, `vec_sum_i32`, `vec_sum_i64` | the exact sum is outside `i64`; an empty list's sum is `0` |
| `value_if` | its condition is false |
| `body_column_i8`, `body_column_i16`, `body_column_i32`, `body_column_i64`, `body_column_f16`, `body_column_f32`, `body_column_f64`, `body_column_str` | the body is not JSON or holds no rows, or a row's column is absent, `null`, or not a value of the column's type (an integer in the carrier's range; a finite number within a float carrier's range, text naming none, such as `"NaN"`, being no number; a string): the whole column is `None`, never a list short one entry |
| `json_field` | the object has no field of that name, or the input is not an object; a field holding `null` is `null` |
| `str_to_json` | the text is not JSON; the text `null` is `null` |
| `array_len` | the text is not a bracketed array; `[]` is `0` |
| `array_at` | the array is empty, or the text is not a bracketed array |
| `str_to_u64` | the text is not a whole `u64` |
| `str_digit_suffix` | the text does not end in a digit, or the run of digits is too long for a `u64` |
| `normalize_vector` | the text is not a bracketed list of numbers |
| `regex_extract` | the pattern does not match |
| `from_base64`, `from_base32` | the text is not base64 (base32); the empty text is the empty byte string |
| `dynamic_weighted_select` | the spec names no values |
| `stability`, `is_stable` | the window is empty: both of `stability`'s outputs, the level and the signal, and `is_stable`'s verdict |
| `csv_field` | the row is too short to hold the column; an empty field is `""` |
| `jsonl_field` | the path reaches nothing, or `null`, in the line |
| `vector_at`, `query_vector_at`, the `*neighbor_indices_at` and `*neighbor_distances_at` accessors, `metadata_results_at`, `metadata_results_len_at`, the `*_live_indices_at` and `*_live_depth_at` accessors | the facet has no records |
| `metadata_value_at`, `predicate_value_at` | the facet has no records, or the record is empty |
| `dataset_distance_function` | the dataset declares no `distance_function` |
| `dataset_facets`, `dataset_profile_name_at`, `profile_facets`, `profile_base_count` | the group has no profile; for `profile_base_count`, also a profile that declares no base count |
| `matching_profile_name_at` | no profile matches |
| `predicate_band_at` | no band is read from the predicate's selectivity |
| `u64_div`, `u64_mod`, `f64_div`, `f64_mod` (the `/` and `%` operators), `div_wire`, `mod_wire` | the divisor is zero |
| `checked_add`, `checked_sub`, `checked_mul` | the exact result is outside `u64`: past `u64::MAX`, or below zero |
| `trunc_u64`, `round_u64`, `floor_u64`, `ceil_u64` | the input is NaN; a number out of range saturates at `0` or `u64::MAX` |
| `ceil_to_multiple` | the multiple is zero, or the least multiple at or above the value is past `u64::MAX` |
| `multiples_at_least` | the multiple is zero |
| the `floor_`, `ceiling_` and `closest_` selectors of `base10`, `decade`, `binomial` and `fibonacci` | the input is not a positive finite number; for `floor_fibonacci`, also below 1 |

A `#[polydat_node]` whose body returns `Option` of a tuple answers
`None` on every output at once, as `stability` does: a kit's `false`
marks every output of its step.

A `None` input of these nodes is `None` by Rule 1. `json_text` and
the `body_column_<t>` nodes take a `Value` argument and still follow Rule 1
(`#[polydat_node(propagates_none)]`): the text of a document that is not
there is `None`, not the empty string, so `str_eq(json_text(doc), "")`
is `None` for a document never set. The counts `vec_len_*`,
`vec_count_below_*` and `vec_intersect_count_*` answer `0` for an empty
list, and `vec_position_*` the length.

The other text and JSON readers were checked against this rule:
`json_to_str`, `json_to_str_pretty`, `json_merge`, `escape_json`,
`str_concat` and `printf` follow Rule 1 and never see a `None`, and
answer a value for every value they read; `to_json(None)` and
`json_with(key, None)` write JSON's `null`, the explicit rendering of
absence; and `exactly_one_value(None)` fails by name.

A failure is not a missing value, and is not answered with one either:
a dataset record its reader cannot read, a dataset handle of another
kind than the node reads (`vector_dim` of a metadata facet), and a
temp directory whose path is not UTF-8 fail by name, where they read
as an empty vector, `0`, `""` or `/tmp`. A constant that names nothing
to draw from, a `char_buf` or `random_string` charset with no
characters, or an `emit_row` format no emitter writes, is refused when
the program is built.

The arithmetic nodes in the table are lowered to dedicated native
operations rather than kits: each tests for its `None` with one compare
and branch and leaves the code there, as a kit's `None` does
([engines.md](engines.md) §3.3). A node whose documented contract
defines the answer keeps it: `u64_add`, `u64_sub` and `u64_mul` wrap,
the float-to-integer conversions saturate a number out of range, the
interval rounders (`round_floor` and its kin) answer `x` for an
interval that is not positive, and `vec_cosine_f32` and
`vec_cosine_f64` of a zero vector answer `0.0`, the catalog's stated
convention for a vector with no direction. A division of two `u64`s by
a divisor known at compile time to be a nonzero `u64` is built as `div`
or `mod` by the constant, which cannot answer `None` and pays no test:
an integer literal, `x / 7`, and as well a `const` whose value is known
at compile time, `const k := 7` then `x / k`, or any expression of
literals, library calls and such consts, `x % (k + 1)`, which the
compiler folds as the build folds a constant. A `const` is what its
literal is. One that reads an extern is not known until the kernel is
initialized, and its division keeps the call as written.

A call that has no answer for any input is refused when the program
is built, where it answered a made-up value on every cycle: `min()` and
`max()` with no argument (a variadic node's declared minimum,
`variadic_min`, is enforced when the call is built), a `shuffle` with
no `size` or a `size` of 0, a `hash_range` with a `max` of 0 (the empty
range `[0, 0)`), `div` and `mod` by the constant 0, and
`u64_div`, `u64_mod`, `f64_div` and `f64_mod`, or the `/` and `%`
operators, by a divisor known at compile time to be zero: the literal
`0` or `0.0` (`u64_div by the constant 0 has no answer for any input`),
or a `const` or expression of consts whose value is
(`u64_div by the constant `z`, which is 0, has no answer for any
input`). So are `div_wire` and `mod_wire` by a divisor, and
`ceil_to_multiple` by a multiple, known at compile time to be zero, a
literal or an expression of literals and such consts: their ports
declare `NonZeroU64`, and a constant source that fails a port's
constraint is refused in every scope (graph_compiler.md §2.3, `port
'divisor' of 'o' (mod_wire) must be non-zero, but its source is the
constant 0: the call has no answer for any input`). A zero that arrives
at cycle time is their `None`, never a panic.

A constant argument is not stood in for either. One whose literal is
of another kind than its parameter's type is refused when the program
is built, naming the function, the parameter, the type and the literal
([library_catalog.md](library_catalog.md), "Parameter resolution and
validation"); it was read as `0`, `0.0` or `""`.

## Side channels

A side channel is a node whose purpose is what it writes outside the
graph: a log line, a line on standard error, an emitted row. Where an
ordinary node over `None` does not run (Rule 1), a side channel accepts
`None` and writes it as absence, because a value that is not there is
what the channel is there to show; skipping would hide it.

- `log_debug`, `log_info`, `log_warn` and `log_error` write
  `log_<level>: None` for a `None` input, the text `None` and never the
  empty text an empty string writes, and pass the `None` on. So
  `log_warn("w {e}")` over an unset `e` logs `log_warn: None`, since the
  interpolation is `None` by Rule 1, where it wrote an empty line.
- `inspect` prints `[inspect:<label>] None`, the value's `Debug` form,
  and passes the `None` on.
- `emit_row`, which `polydat run --emit` appends, writes a row on every
  cycle whatever its values: a `None` is `null` in `jsonl`, an empty
  field in `csv` (where an empty string is the quoted `""`), and its
  `name=value` pair is left out in `map`. A row is never dropped.

A side channel reads its value like any node: on pure native an unset
extern it reads is refused, as every read of one is.

## Interaction with `set:` and the grammar invariant

The workload-parser sugar `set: { X: "{Y}" }` desugars to:

```
const X := "{Y}"
```

This is canonical Polydat grammar, and the desugar produces no
special-case AST. The semantics are defined by **how Polydat compiles
and evaluates `const NAME := <expr>`**, not by the sugar layer.

Under Rule 1, `const X := "{Y}"` with `Y` unbound evaluates to
`Value::None` at initialization. Initialization then takes the value of
the input slot `X`, which holds nothing unless the compiler gave `X`
that slot. The conditional-shadow compiler rule below gives `X` that
slot.

## Conditional-shadow semantics for `const`

The rule is applied where consts are captured for initialization
(`compile/assembly.rs`), which every entry point reaches, for all
four engines (the interpreter, the closure tier, native, and pure
native). A const whose expression, as assembled, reads at least one
kernel input gets an implicit input slot `NAME` of its own name,
typed as inferred, unless an input of that name is already declared;
this is in addition to its const slot `__const_NAME` and the output
`__init_NAME` that computes its expression. A name the expression
references must itself be bound: an undeclared one is an unknown
wire, or, in a file that declares no `input`, an inferred coordinate,
which a const may not read. The binder
fills the input slot `NAME` from the enclosing scope's `NAME`
binding, if any, before the kernel is initialized. Initialization
then provides the fall-through:

1. It evaluates `__init_NAME`. A real value is the const's value.
2. A `Value::None` falls back to the input slot `NAME` (the
   `fallback` of the const's `ConstInit` record), and the const's
   value is whatever the binder wrote there, or `Value::None` when
   the enclosing scope has no `NAME`.

The value is written to `__const_NAME`, and the const `NAME` reads
it. As a result, `const NAME := <expr>` is a *conditional shadow*
when its RHS can evaluate to None. A real value shadows the outer
binding; a None leaves the outer binding visible. The `set:` sugar remains canonical
Polydat, and the semantics come from the compiler's handling of every
const, not from special-casing the sugar.

**Pure-literal exception:** a const whose expression reads no kernel
input (e.g. `const x := 1`, the form a comprehension's per-iteration
binding takes, or `const b := a + 1` over such a const) gets no input
slot. It always has a real value, never takes the fall-through path,
and must not appear as an input slot. Reading a kernel input is the
exact criterion; naming another binding is not.

**Wiring composition (`materialize_wiring_from_outer`):** the read
invariant of [wire_materialization.md](wire_materialization.md)
requires that reading `X` on the inner scope returns what
`outer.lookup(X)` returns. An outer const's value is fixed at the
outer kernel's initialization, and it is already the fall-through
value when the outer const's own expression yielded None, so step 2
of the materializer copies the value returned by `outer.lookup`
instead of attaching a cell. A const does not change during its
kernel's life, so a copy is exact. For a non-const computed output,
whose value changes when its inputs change, cell attachment is the
correct primitive, because consumers need the value broadcast live.
Conditional-shadow `const` thereby extends the read invariant: to its
consumers, a const whose output is None is structurally identical to
no const declared.

The rule produces four behaviors:

- a const whose interpolation resolves shadows the outer binding of
  the same name;
- a const whose interpolation is unbound falls through to the outer
  binding;
- a None in a middle scope is transparent to its descendants: the
  fall-through is transitive through any number of scope layers;
- a pure-literal const is not auto-externed.

When both the outer and the inner scope declare `const NAME := <lit>`
with non-None values, the inner const shadows the outer through the
normal `get_constant` path; the fall-through applies only when the
inner const evaluates to None.

## Implementation correspondence

- `EngineCore::eval_node` enforces Rule 1 on the interpreter for
  `Printf` and every node that does not declare `accepts_none_inputs`.
  The closure tier's step guard and the hybrid kernel's
  `run_hybrid_step` enforce it through the None mask on the closure
  tier and native, and run a None-accepting node's typed evaluation
  (`compile::none_path::NonePath`) when one of its inputs is None.
  Native code never receives a None: a native segment with a None on
  a boundary input answers None on every output, or, when a member
  accepts None, evaluates each member through its own `NonePath`
  (`compile::none_path::SegmentPath`), and an interpreter cone with
  such a member declares `accepts_none_inputs` and evaluates its
  members through their own `eval` (`JitConeNode::eval_members` in
  `compile/cone.rs`). Pure native
  refuses a pull whose output depends on an unset extern
  (`Externs::unset_read` and the per-output input lists;
  [engines.md](engines.md) §3.3).
- Pure native answers `has_value` and `default_or` over a node's
  `None` from the presence slot the node's step writes
  (`PureNoneReach` and `presence_step` in `compile/assembly.rs`,
  `presence_slot_call` and `checked_copy` in `compile/jit/codegen.rs`).
  Over a value nothing in the program can make `None`, `has_value` is
  the constant `true` and `default_or` a copy, as before: a `None` there
  could only come from an unset extern, whose pull pure native refuses,
  or a strict reader's step, which fails first.
- `default_or` is the explicit None-aware fallback primitive for
  Rule 2. It declares its two arguments of one type
  (`#[polydat_node(same_type(value, fallback))]`), so the fallback's
  port has the value's type and the assembler adapts or refuses a
  fallback of another. `NonePath` encodes an answer by its port's
  type through the functions the fold's seeding uses
  (`compile::fold::carrier_bits`, `limbs_of`, `scratch_holds`).
- The compiler's conditional-shadow auto-extern rule
  (`assemble_parent`), `materialize_wiring_from_outer`, and
  `Kernel::init`'s fallback implement scope fall-through. Strict mode
  (composition_substrate.md L2.f) detects a silent fall-through by
  reading `__init_NAME`, the const's own value before the fallback.
- `Value::to_display_strict` is the Polydat primitive required by
  Rule 3; the host renderer constructs the bind-point error.

## Why this is safe

- **The desugar invariant is preserved.** `set:` produces canonical
  Polydat; the semantics come from how the compiler handles `const`,
  not from special-casing the sugar.
- **Resolved bind points keep ordinary rendering semantics.** Rule 1
  adds one boolean check per placeholder slot on the hot path.
- **Absent bind points fail visibly.** A `Value::None` propagates and
  then arrives at one of three places: the fall-through path, Rule 3's
  render-time error, or, if the author wrote a `default_or`, the
  authored fallback.
- **`Value::None` semantics are unified.** Every operation that
  consumes a value either propagates None or refuses to coerce it
  silently. This holds on the interpreter, the closure tier, and
  native; pure native admits no None, because it refuses a pull whose
  output depends on an unset extern and serves every other pull, and
  answers a node's None where `has_value` or `default_or` takes it and
  fails it by name where anything else reads it.

## See also

- [Scope Model](scope_model.md) — scope chain, visibility rules,
  two-tier lookup.
- [Wire Materialization](wire_materialization.md) — cross-scope wire
  materialization invariants.

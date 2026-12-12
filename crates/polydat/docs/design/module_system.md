---
type: specification
title: Module System
timestamp: 2026-12-11
description: File-backed module discovery, typed module interfaces, call resolution, and graph inlining.
tags: [language, compiler]
---

# Module System

This specification defines how Polydat modules are written, found, called,
and compiled. A module is a named, reusable group of bindings with a typed
signature. A program calls it like a function, the compiler finds its
definition in the program itself, in `.polydat` files on disk, or in the
embedded standard library, and the compiler then copies the module's body
into the calling program (inlining), so no module boundary remains at
runtime.

**Related specifications:** module definitions use the grammar in
[polydat_grammar.md §13](polydat_grammar.md#sec-modules); their compiled
composition semantics use the inline mode in
[scope_model.md](scope_model.md).

## 1. Module definition

A formal module is a typed, function-shaped definition inside a `.polydat`
source file:

```polydat
hash_range(input: u64, max: u64) -> (value: u64) := {
    h := hash(input)
    value := mod(h, max)
}
```

The signature is explicit:

- parameters are ordered `(name: type)` entries;
- outputs are ordered `(name: type)` entries; and
- the body is a sequence of ordinary Polydat statements.

A caller invokes the module with normal function-call syntax, passing one
argument per parameter, and binds the module's outputs to wires of its own.
There is no separate `use` or import statement:

```polydat
bounded := hash_range(input: cycle, max: 1000000)
```

Tuple destructuring binds multiple declared outputs in declaration order.
Requesting more targets than the module declares is an error.

## 2. Resolution

When the compiler meets a call, it decides what the called name refers to
in the following order.

1. **The program's own modules.** Every formal module defined in the
   program being compiled is registered by name before any statement
   compiles. It therefore resolves without a source directory, and it
   shadows a native node or registered factory of the same name: a program
   that defines `pick` calls its own `pick`.
2. **Native nodes and registered factories.** Every other call name is
   resolved by the normal call-resolution precedence.
3. **The module chain.** A name not resolved by the node registry is
   looked up as a Polydat module, in this deterministic order:
   1. the compiler's per-compilation module cache, which holds the
      program's own definitions and every module resolved so far;
   2. `<name>.polydat` in the source directory, and compatible subgraph
      exports discoverable there (§3);
   3. the same lookup in each configured Polydat library directory, in
      caller order; and
   4. the embedded standard library.

The following flowchart shows this order for one call name.

![Resolution of a call name: a formal module defined in the program, then native nodes and registered factories, then the module cache, the source directory, the library directories in caller order, and the embedded standard library; a name found nowhere is a compile error](../diagrams/module_system-resolution.png)

Directory lookups read and parse each `.polydat` file once per process and
reuse the parse while the file's modification time is unchanged. A cold
compile of a large directory therefore parses each file once rather than
once per unresolved name, and the compilers for `for` bodies and for
element-type probes (a generator expression compiled on its own to learn
the type of its elements) reuse the same parses. Files within a directory
are visited in name order, so resolution does not depend on the platform's
directory ordering.

Failure to resolve the name through either the node registry or the module
chain is a compile error. File read, parse, signature, and inline errors
include the module name in the diagnostic.

The public construction surfaces select the available lookup roots:

- `compile` uses registered nodes and the embedded standard library;
- `compile_interpreter` with `CompileOptions::source_dir`
  additionally supplies a source directory, and with
  `CompileOptions::lib_paths` (the binary's `--lib`) ordered library paths.

## 3. Formal and compatibility modules

Resolution first searches a file for a formal `ModuleDef` whose name matches
the call. Its parameter and output names, types, and body define the
complete interface.

For source compatibility, a file without a matching formal definition may
export a binding with the requested name. The resolver extracts that
binding's transitive dependency subgraph, treats the subgraph's unbound
references as inputs, and exposes the requested binding as the sole output.
Inferred inputs are sorted, so positional calls to a compatibility module
are deterministic. This extraction form has no declared boundary types;
normal graph assembly still type-checks all resulting wires.

## 4. Argument contract

A call's arguments are matched to the module's parameters by the rule
every call follows ([polydat_grammar.md](polydat_grammar.md) §8): a
named argument fills the parameter of its name, and each positional
argument the first parameter no argument has filled yet, in order. An
argument past the parameters, a name the module has no parameter of,
and a parameter given twice are refused, naming the module, in the
words a library node's call is refused in (``line 5, col 6: `m` takes 1
argument (`x`), and got 2``). A formal module's every parameter is
required; a compatibility module's may fall through to a name of the
caller's. A call binds no more targets than the module has outputs.

A formal module is closed: its body reads its parameters and its own
bindings, tiles and producers, and nothing of the scope that calls it,
so a call means the same thing wherever it is written. A body that
reads any other name is refused where the module is called, naming the
module and the name: `m(x: u64) -> (y: u64) := { y := x + cycle }`
called as `m(5)` is ``module `m` (line 2) reads `cycle`, which is
neither one of its parameters nor a binding of its body; a module reads
only what its call passes it: declare `cycle` a parameter and pass
it``. A tile's own projection elements (`@for k in 1..3`), and the
coordinates of a producer the body binds (`@for grid` over
`grid := for k in …`), are the body's own.

A formal module's parameter is a typed slot: the argument reaches the
body as a value of the declared type.

- A wire argument reaches it by the language's one widening relation
  ([type_system.md](type_system.md) §3, "The widening relation"): a
  `u8` for a `u64`, a `u64` for an `f64`, a `bool` for a `u64`. Any
  other is refused, naming the module, the parameter, the argument and
  both types: `mt(x: u8)` called with `cycle` is ``module `mt`: its u8
  parameter `x` takes `cycle`, a u64, which does not widen to u8``.
- A literal argument is a value of the declared type by the rule of a
  call's literal ([polydat_grammar.md](polydat_grammar.md) §8): `mu8(5)`
  passes the `u8` `5`, `mi(2)` the `i64` `2`, `mf(2)` the `f64` `2.0`.
  One outside the type's range is refused in the words of the range
  refusal, and one of another kind (`1.5` for a `u64`, `"[1]"` for a
  `json`, `1` for a `bool`) is refused, naming the parameter.
- A list literal is a constant list of the declared list type.
- A `dyn` parameter takes any argument as it is.

In the body the parameter is of its declared type, so `type_of(x)` of a
`u8` parameter is `"u8"` whatever the caller passed. An argument whose
value is known when the program is built (a literal, a known `const`)
stays known through the parameter, so a constant parameter of a node in
the body takes it, and so does one the caller's `const` over an extern
fixes when the kernel is initialized (polydat_grammar.md §8).

Parameter and output types are the port-type keywords of the type system
([polydat_grammar.md](polydat_grammar.md) §15), one keyword per type: a
caller's `Str` wire satisfies a parameter declared `str`; or record
types, written out (`{n: u64, mean: f64}`) or by a `type` alias the
module's file, the program, or a library file declares
([type_system.md](type_system.md) §8.2). A name that is neither a type
keyword nor such an alias is refused where the module is defined,
naming the module, and a retired spelling such as `String` is refused
with the keyword to write.

### 4.1 Record parameters and outputs

A record parameter is passed as its members
([type_system.md](type_system.md) §8.4). The argument is a record
expression of the parameter's type (a record binding, a call answering
one, a member that is one), compiled once in the caller; the body reads
it under the parameter's name, `w` and its members `w.n`, `w.mean`, and
may pass it on whole. Any other argument is refused, naming the module,
the parameter and both types: ``module `s`: its parameter `w` is a
record {a: u64}, and `p` is a record {level: f64, stable: bool}; a
record parameter takes a record of its type``. A record argument for a
parameter of one value is refused as a record anywhere one value is
wanted.

A record output is the body's record binding of the output's name,
which must be of the declared type; a body that binds no record of that
name, or one of another type, is refused naming the module, its line and
the output. A call answers its one output, or, with several outputs, a
record of them: `x := m(…)` binds that record, and `(a, b) := m(…)`
destructures it by position, so a module with one record output
destructures by the record's members.

The closed-body rule above covers members: a body reads members of its
parameters and of its own bindings, and a dotted name whose first level
is neither is refused as any name the module does not have.

An output's declared type is the module's contract with its caller, who
reads the output as that type whatever the body computes it with:

- a body that answers the declared type gives it as it is;
- a body that answers a type that widens to the declared one, by the
  language's one widening relation, the one a parameter applies
  ([type_system.md](type_system.md) §3, "The widening relation"), gives
  it widened: `bool` to any integer or float, `u8` to `u64`, `u32` to
  `i64`, `i16` to `f32`, `f32` to `f64`, every integer to `f64` (which
  rounds above 2^53, as `u64 as f64` and an operator's `to_f64` do), and
  the rest of that family. So
  `is_big(x: u64) -> (c: u64) := { c := x > 3 }` answers the `u64` `0`
  or `1`, not the comparison's `bool`;
- a body that answers any other type is refused when the program is
  built, naming the module, its line, the output and both types:
  ``module 'half' (line 3): output 'c' is declared u64 but its body
  answers f64, which does not widen to u64``. That covers a narrowing
  (an `f64` for `u64`, an `i64` for `u64`), a truth (a `u64` for
  `bool`, which `as bool` reads), and a conversion that is not a
  widening (a `str` for `u64`, a `u64` for `str`). Declare the output
  as the body's type, or convert in the body with the node that says
  how (`round_u64`, `format_u64`, …).

An output declared with no type, a compatibility module's (§3), keeps
the type its body answers.

When the compilation entry point's `strict` flag is true:

- graph inputs require explicit declarations;
- every module argument must be named; and
- every module input must be supplied by the caller rather than falling
  through to an outer coordinate.

The strict compilation flag is also `pragma strict` at the program's
top scope: the program compiles as if that pragma were written at its
top, so `strict_values`, `strict_types`, and strict name checking,
which `strict` implies, hold in the program and in every scope that
inherits its pragmas. A module body compiles under its own pragmas
alone, under a strict host as under any other. The pragmas combine
through the rules in
[polydat_grammar.md §14](polydat_grammar.md#sec-pragmas).

## 5. Inlining

A module call is a compile-time graph operation. For each call, the
compiler:

1. allocates a unique prefix for internal binding names;
2. maps module parameters to caller expressions, each through a typed
   slot of the parameter's declared type where the argument is of
   another (§4);
3. rewrites and compiles body bindings in source order;
4. verifies that every declared output was produced, of a type its
   declared type holds (§4); and
5. installs passthrough nodes of each output's declared type (the
   body's type for an untyped output) from the internal outputs to the
   caller's target names, the assembler inserting the exact widening
   between a body's answer and a wider declared type.

A module that reaches itself, calling itself directly or through other
modules, has no end to inline, and is refused when the program is built,
naming the cycle: ``module `ping` (line 2) calls itself: `ping` →
`pong` → `ping`; a module is inlined where it is called, so one that
reaches itself has no end``. Recursion through a function argument
(§8) is refused the same way.

Input declarations are satisfied by the caller and are not copied into the
host graph. Nested module definitions, extern declarations, and cursor
declarations are not inlined as body nodes. A module body is a pragma
scope of its own: its bindings, and the holes and projection bodies of
its tiles, compile under the module's own pragmas and no others, and the
module's pragmas do not apply to the host
([polydat_grammar.md §14.1](polydat_grammar.md#sec-pragma-scoping)). The resulting nodes go through the host program's
single wiring validation, lifecycle analysis, topological ordering,
dead-code elimination, fusion, and engine selection passes. No runtime
module boundary remains.

## 6. Invariants

1. A module call has the same observable value sequence as its inlined body.
2. Every generated internal name is unique to one call site.
3. Formal parameter and output order is stable and controls positional
   mapping.
4. A formal output that is not produced by the body is a compile error,
   and so is one the body produces in a type its declared type does not
   hold every value of. A caller reads every typed output as its
   declared type.
5. Module resolution and inlining complete before program assembly; runtime
   evaluation never performs filesystem lookup.
6. Caching, invalidation, purity, and execution-tier behavior are
   determined by the compiled DAG, not by the source file boundary.

## 7. Modules and bodies

A `for` body ([The `for` Construct](for_traversal.md) §4) compiles as a
child program with the settings its parent used: the source directory,
the ordered library paths, the strict flag, the diagnostic context label,
the cursor limit, and the pragma set, to which the body's own pragmas are
added ([polydat_grammar.md §14.1](polydat_grammar.md#sec-pragma-scoping)). The child compiler also starts with
the parent's module cache as it stood when the body was lowered. That
cache holds the program's own formal definitions (registered before any
statement compiled, §2) and every module the parent had resolved by then.
The body therefore resolves a module defined in the program itself, and a
module the parent already found on disk, without a source directory of its
own. The body is compiled from this same record on each of the four
engines (the interpreter, the closure tier, native, and pure native), so a
body sees the same modules on all four.

A tile projection body ([Polytile](polytile.md) §6) compiles as a `for`
body does, with the settings of the scope the tile is written in: the
source directory, the library paths, the strict flag, the modules
resolved so far, and the pragma set in force there. A tile has no
pragmas of its own, so its projection bodies and its holes compile
under that scope's set.

A tile declared inside a module body is inlined with the call under the
call's prefix, as every other statement of the body is, and compiles
under the module's pragmas (§5). A producer bound
in a module body (`name := for ...`) is bound under the prefix as the
`streamer` constant the `for` expression lowers to.

## 8. Function parameters

A module parameter may have a function type
([type_system.md](type_system.md) §9): `f: fn(f64) -> f64`, or the name
of one declared with `type`. It takes a function **when the program is
built**, one of:

1. a formal module, by name: `welford_step`;
2. a library node by name, with no constant left open: `f64_add`,
   `f64_neg`; its parameters are its wire parameters, and a node with an
   optional constant takes its default;
3. a **partial application**: a call that leaves each open parameter as
   the hole `_` ([polydat_grammar.md §8.2](polydat_grammar.md#sec-holes)),
   by name (`scale(k: 1.5, x: _)`) or by position (`scale(1.5, _)`). It
   is a function of its holes, in the order they are written. Its filled
   arguments are expressions of the calling scope, wires included,
   evaluated there as a module's arguments are; a library node's
   constant is filled, never left open (`hash_range(_, 100)` is
   `fn(u64) -> u64`). It takes what the constant takes in a call: a
   value known when the program is built, or, for a state constant, one
   fixed when the kernel is initialized
   ([polydat_grammar.md §8](polydat_grammar.md)), so
   `shuffle(_, size: n)` over `const n := length` is the permutation of
   the length the host sets.

A hole may rename its parameter: `lo: _ as extrema`. The partial
function's parameter is then called `extrema` wherever the function is
applied, so a body that calls it by name writes `step(extrema: …)`. The
alias renames only the open parameter, and binds nothing in any scope.

```polydat compile
input cycle: u64
type Pick := fn(f64, f64) -> f64
twice(f: fn(f64) -> f64, x: f64) -> (y: f64) := {
    y := f(f(x))
}
quad(g: fn(f64) -> f64, x: f64) -> (y: f64) := {
    y := twice(g, twice(f: g, x: x))
}
blend(step: Pick, a: f64, b: f64) -> (y: f64) := {
    y := step(extrema: a, weight: b)
}
scale(k: f64, x: f64) -> (y: f64) := {
    y := k * x
}
mix(lo: f64, hi: f64, w: f64) -> (y: f64) := {
    y := lo + w * (hi - lo)
}
v := cycle as f64
a := twice(scale(k: 1.5, x: _), v)
b := twice(f64_neg, v)
c := quad(scale(2.0, _), v)
d := blend(mix(lo: _ as extrema, hi: 10.0, w: _ as weight), v, 0.25)
```

`a` is `1.5 * (1.5 * v)`, `b` is `v`, `c` is `16.0 * v`, and `d` is
`v + 0.25 * (10.0 - v)`.

**Substitution at build.** A function parameter is not a value at run
time. Inlining a module that takes one binds the parameter to its
argument, and each call of the parameter in the body is the call of the
function with the body's arguments in its holes: `f(x)` above is
`scale(k: 1.5, x: x)`. Positional arguments fill the holes in the order
they are written, named ones the holes of their names, aliases included.
The call then inlines or builds as any call does, its answer reaching
the parameter type's result by widening. Nothing is dispatched at run
time, so the function runs where its body would, in native code like
any other inlined call, and every engine answers what the program
written out by hand answers.

**The shape is checked** when the module is inlined: the argument's
open parameters, in order, then its result, against the parameter's
type, each parameter type reaching its open parameter's and the
argument's result reaching the type's by the widening relation
(type_system.md §9). A mismatch is refused, naming both: ``module
`twice`: its parameter `f` is fn(f64) -> f64, and `scale` is fn(f64,
f64) -> f64``. A value where a function is taken is refused, and so is
a call with no hole: a call with no hole is an ordinary call everywhere,
a value, so a missing required argument is refused as in any call.

**Functions are second class.** A function is passed to a module
parameter and passed on to another module's function parameter (`quad`
above), and is never stored in a wire, an output, a list or a cell, and
never returned. This is the boundary that keeps it free at run time.
These are refused when the program is built:

| Written | Refusal |
| --- | --- |
| a hole outside a function position, `a := scale(k: 1.5, x: _)` | ``line 7, col 6: `scale(k: 1.5, x: _)` has a hole `_`, so it is a function, and only a function-typed module parameter takes one; fill every parameter to call it here`` |
| two holes of one name, alias or not | ``two holes are named `z`, at line 7, col 21 and at line 7, col 32; each open parameter of a partial application has a name of its own`` |
| an alias that is a type keyword or a `type` alias, `_ as f64` | ``the hole `_ as f64` at line 7, col 29 is named `f64`, which is a type; `as` after `_` names the open parameter and never casts, so its name is no type`` |
| an alias on a filled argument, `k: 1.5 as extrema` | the cast to a type there is not: ``unknown type `extrema` in `... as extrema` cast; `as` names a type, and renames a parameter only after a hole`` |
| a body that reads a function parameter as a value, `g := f` | ``module `keep` (line 2): its parameter `f` is a function, and `g := f` reads it as a value; a function is called, or passed to a module's function parameter, and is never stored in a wire, an output, a list or a cell`` |
| a function output | ``output `y` is the function type `fn(f64) -> f64`; a module answers values, and a function is never returned`` |
| a call of a function parameter with the wrong number of arguments | ``line 3, col 10: `f` takes 1 argument (`x`), and got 2; `f` is the function parameter fn(f64) -> f64 of `twice` `` |
| an argument of a type that does not reach the parameter type's | ``line 3, col 12: `f` is the function parameter fn(f64) -> f64 of `twice`, and its parameter `x` takes `"text"`, a str, which does not reach f64`` |
| recursion through a function parameter | ``module `walk` (line 3) reaches itself through a function argument: `walk` → `walk` (as a function); a function argument is inlined where its parameter is called, so recursion through function parameters has no end, as a module's through its calls has none`` |
| a hole on a node's constant, or on a module's function parameter | ``the hole leaves the constant `max` of `hash_range` open, and a constant is fixed when the program is built; fill it`` |
| a variadic node by name, or a compatibility module | ``takes any number of arguments, so it has no one shape``; ``has no typed signature`` |

A name in a function position is a function, not a wire: `twice(f64_neg,
v)` reads `v` and nothing named `f64_neg`, so no input is inferred for
it.

### 8.1 Any function, and comprehensions

`fn(...) -> T` is the variadic function type: a parameter of it takes a
function of any open parameters whose result reaches `T`, and the body
calls it with the arguments its holes take, which the function's callee
checks, or passes it on. A parameter of the comprehension type `for`
takes, when the program is built, a `for` expression or the name of a
producer, and the body uses the parameter where a comprehension goes: as
a `fold`'s source ([comprehension_forms.md](comprehension_forms.md)
§9.5.5), or passed on to another module's `for` parameter. The standard
library's reducers are written so:

```polydat compile
input cycle: u64
average(source: for, f: fn(...) -> f64) -> (m: f64) := {
    m := mean_of(source, map: f)
}
scaled(i: u64, k: f64) -> (y: f64) := {
    y := to_f64(i) * k
}
m := average(for i in 0..{cycle}, scaled(i: _, k: 0.5))
```

An argument of a `for` parameter that is no comprehension is refused
(``module `mean_of`: its parameter `source` is the comprehension type
`for`, and `3` is no comprehension; pass a `for` expression or the name
of a producer``), and so is a `for` output.

A body whose own comprehension reads a parameter through a placeholder
(`for i in 0..{n}`) reads it by name, so an argument the caller wrote as
an expression (`cycle + 1`) is computed once, where the module is
inlined, onto the wire the placeholder names.

**Bodies inside a module.** A tile's projection body and a `fold`'s
per-tuple body are programs of their own, compiled apart from the
inlining around them. A call of a function parameter in one is written,
before it is compiled, as the call of the function the parameter is
bound to, with its filled arguments the calling scope's wires, so it
runs as it would in the body (where it was refused as an unknown
function).

### 8.2 A library node's parameter that takes a function

A library node's constant parameter may take a function as well as its
constants, when the node declares the function type it takes
(`ParamSpec::function`; `#[poly_function("fn(vec_f64) -> f64")] f:
Const<&NodeFunction>` in a `#[polydat_node]`). `stability_profile`'s
`reducer` takes a built-in reducer's name or a `fn(vec_f64) -> f64`. A
call passes there what a module's function parameter takes: a module or
a library node by name, a partial application, or a function parameter
of the module whose body the call is in, checked against the declared
type as above:

```polydat compile
extern xs: vec_f64
scaled_sum(v: vec_f64, k: f64) -> (s: f64) := {
    s := vec_sum_f64(v) * k
}
p := stability_profile(xs, [8], buckets: 2, reducer: scaled_sum(_, 2.0), min_samples: 2)
q := stability_profile(xs, [8], buckets: 2, reducer: vec_max_f64, min_samples: 2)
```

The node is no inlining, so the function cannot be substituted into it.
The compiler compiles the function's body with the program, once, as a
body program whose inputs are the function's parameters and whose
output is its result, as a `fold` compiles its step, and builds the node
with it (`library::function::CompiledFunction`); the node calls it with
the values it computes, on every engine, the body running on the
interpreter with native cones. A filled argument is evaluated when the
program is built, so it is a constant; one computed per cycle is
refused, since the node has no wire for it (``line 6, col 53:
`stability_profile`: its parameter `reducer` takes the function type
fn(vec_f64) -> f64, and `scaled_sum(_, to_f64(cycle))` fills a parameter
with a value computed per cycle; the function is compiled with the
program, so its filled arguments are constants (module_system.md
§8)``). A function whose shape does not fit is refused naming both
types, and a function type whose parameters or result are not values
is refused where the node is called.

**Implementation.** `polydat-core/src/dsl/functions.rs` (function
arguments, their shape, the substitution and the refusals, and a
library node's function argument, `node_function_argument`),
`polydat-core/src/dsl/modules.rs` (binding a function parameter while a
module inlines), `polydat-core/src/library/function.rs` (the compiled
function a node calls).

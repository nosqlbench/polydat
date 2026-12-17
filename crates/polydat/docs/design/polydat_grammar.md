---
type: specification
title: The Polydat Grammar
timestamp: 2026-12-11
description: "The normative surface language: lexical rules, productions, operators, type inference, casts, modules, and the G-axioms."
tags: [language]
---

# The Polydat Grammar

This document specifies the Polydat surface language: its lexical
grammar, statement and expression productions, type-naming vocabulary,
desugaring and projection behaviour, and rejection rules. It also
states the type rules and the six G-axioms that the substrate,
compiler, runtime, and embedding specifications depend on
(§[18](#sec-gaxioms)), and lists the productions
(§[21](#sec-productions)). Every example in it is checked by the test
suite (§[0.1](#sec-roundtrip)).

**Ownership:** the `polydat-grammar` crate.

**Related specifications:** [`graph_compiler.md`](graph_compiler.md)
(the compilation passes applied to what this document parses),
[`comprehension_forms.md`](comprehension_forms.md) (the algebra behind
the `for` construct, §[16](#sec-for)), [`polytile.md`](polytile.md)
(the semantics of tiles, §[17](#sec-tiles)),
[`type_system.md`](type_system.md) (the adapter machinery behind the
type keywords), and
[`polydat_grammar_programmatic.md`](polydat_grammar_programmatic.md)
(the same examples built through the AST types).

<a id="sec-authority"></a>
## 0. Authority

This document is the normative reference for the Polydat surface
language.

The language is implemented by its own crate, `polydat-grammar`: the
lexer, the parser, the AST and its projector, the free-name collector,
pragmas, the diagnostic types, the tile template parsers, the
comprehension sub-language with its algebra, and the port type
vocabulary, with no runtime behind them. `polydat` depends on it and
re-exports every module at the paths `polydat::dsl::ast`,
`polydat::dsl::parser`, `polydat::iteration::comprehension::parse`, and
`polydat::ast::PortType`. A tool that only reads, checks, or prints
Polydat source can link the grammar crate alone. The runtime defines
what the grammar's results mean when executed: what a type means to a
compiled buffer (its slot color and width) is defined by an extension
trait in `polydat::ast`, and the runtime likewise defines what a
comprehension evaluates to, what a tile renders, and what a cursor
sugar rewrites into.

The following diagram shows the path of source text through the
grammar crate and where the compiler takes over. Operators stay
`BinOp` nodes in the AST and become calls in the compiler.

![Source text passes through the polydat-grammar crate's lexer and parser to a PolydatFile AST, which pp_file prints as canonical source and the polydat compiler compiles](../diagrams/polydat_grammar-pipeline.png)

<a id="sec-roundtrip"></a>
### 0.1 How the examples are verified — the round-trip contract

Polydat ships a projector,
[`polydat::dsl::pprint::pp_file`](../../../polydat-grammar/src/pprint.rs), that turns a
parsed AST back into canonical `.polydat` source. Throughout this spec,
**“the syntax the runtime gives back”** means the output of `pp_file`.

The projector's guarantee is **idempotence**, not textual fidelity:

```text
let p1 = pp_file(parse(src));
let p2 = pp_file(parse(p1));
assert_eq!(p1, p2);            // second-pass print == first-pass print
```

Projection is *canonicalizing*: its output differs from the input text
in three ways.

1. **Every `BinOp` is fully parenthesized.** `y := x + 1` projects as
   `y := (x + 1)`. This is uniformly safe and makes precedence explicit.
2. **String interpolation is desugared at parse time.** `name := "{a}-{b}"`
   parses to a `printf` call and projects as
   `name := printf("{}-{}", a, b)` (see §[9](#sec-interpolation)).
3. **Integer-valued finite floats gain a trailing `.0`.** `60.0` stays
   `60.0`; `6.283185307179586` is preserved exactly.

Code blocks tagged <code>```polydat</code> in this document are parsed
and checked for idempotent round-trip. Blocks additionally tagged
<code>```polydat compile</code> are also compiled (and must succeed).
Blocks tagged <code>```text</code> are illustrative only — EBNF,
token tables, rejected forms, and programs that need wires or modules
this file does not define — and are **not** parsed.

A second document,
[`polydat_grammar_programmatic.md`](polydat_grammar_programmatic.md),
builds a selection of these same kernels **programmatically** through
the public AST types, and the test checks that the two construction
paths project to **identical** canonical syntax
(`pp_file(builder_ast) == pp_file(parse(grammar_src))`). Those paired
examples are flagged **[↔ programmatic]** below.

---

<a id="sec-lexical"></a>
## 1. Lexical basics

Polydat source is a sequence of **statements**. It is
**newline-insensitive and has no statement terminators** — statement
boundaries are determined entirely by the parser, not by line breaks or
semicolons. Identifiers are ASCII `[A-Za-z_][A-Za-z0-9_]*`.

<a id="sec-comments"></a>
### 1.1 Comments

Three comment forms exist; all are stripped by the lexer:

- `#` to end of line
- `//` (and `///`) to end of line
- `/* … */` block comments — **non-nesting**

```text
# a hash comment, to end of line
x := 1   // a line comment after a statement
y := 2   /* a block comment */
/* block comments do /* not */ nest — this trailing text is live code
```

Note that `pragma` (§[14](#sec-pragmas)) is a real first-class statement,
**not** a comment, despite looking directive-like.

<a id="sec-keywords"></a>
### 1.2 Keywords

There are exactly **eleven hard keyword tokens**:

```text
const   input   extern   shared   volatile   cursor   over   pragma   for   tile   type
```

Everything else — including `module`, `as`, `if`, `else`, `range`, and
every type name (`u64`, `f64`, …) — is an ordinary identifier. Three of
the eleven are **soft** in expression position and may be used as names:
`input`, `cursor`, `over`. The other eight (`const`, `extern`, `shared`,
`volatile`, `pragma`, `for`, `tile`, `type`) cannot be used as names.
`type` opens a record type declaration (§[15.1](#sec-record-types)); a
name that only begins with it, such as the function `type_of`, is an
ordinary name. `for` and
`tile` are also the two keywords after which the lexer captures raw
text: the comprehension text after `for` (§[16](#sec-for)) and the
template body after a tile's `:=` (§[17](#sec-tiles)). `as` is a *soft
postfix keyword*: it is a cast only in `<expr> as <type>` position and is
otherwise an ordinary identifier (it is also the conventional module
parameter name). `if` is a soft keyword: `if(` is the call form of the
intrinsic and `if <cond> {` its block form (§[7.1](#sec-if-block)), and
a binding may still be named `if` (`if := …`). An expression cannot
read it by that name, since `if` in expression position opens the
intrinsic.

`_` alone is a **reserved token**, the hole of a partial application
(§[8.2](#sec-holes)): it names nothing, so no binding, parameter or
wire is called `_` (`` `_` at line 2, col 1 is reserved: it is the hole
of a partial application (`m(a: 1, b: _)`), and names nothing; choose
another name ``), and it is written only as a call's argument. A name
that begins with it, `_tmp`, is an ordinary name. `fn` is an ordinary
identifier that opens a function type where a type is written and is
followed by `(` (§[15.2](#sec-function-types)).

<a id="sec-operators"></a>
### 1.3 Operator and punctuation tokens

```text
+  -  *  /  %  **          arithmetic ( ** = power )
&  |  ^  <<  >>            bitwise / shift
&&  ||  !                  logical and/or (eager), NOT by type (§6.3)
==  !=  <  >  <=  >=       comparison
:=                         binding
=                          only after `extern …: T` and `cursor …`
:  ->  .  ,                annotation, module arrow, field access, separator
_                          the hole of a partial application (§8.2)
( ) [ ] { }               grouping, arrays, module bodies
```

Two tokens are easy to confuse:

- `:=` (`ColonEq`) is the **binding** operator, used by *every* binding
  form. `=` (`Eq`) is used **only** by `extern …: T = default` and
  `cursor … = constructor`. `x = 1` is **not** a binding.
- `-` is always the minus token; there is no negative-literal token.
  `-5` is unary negation applied to `5` (§[6.3](#sec-unary)).

There is **no `..` token**: `..` lexes as two `.` tokens, and `range(a, b)`
is an ordinary function call, not special syntax.

<a id="sec-lists"></a>
### 1.4 Lists and commas

A list written with commas holds a value between each two commas, and no
comma before its first element or after its last. This holds for every
such list: a list literal (`[1, 2, 3]`), a call's arguments, a module's
parameters and outputs, a function type's parameters, a comprehension's
list source, bracketed or bare (`k in [1, 2]`, `k in 1, 2`, a tile's
`@for k in [1, 2]` among them), and a zip group's names and sources
(`(a, b) in (xs, ys)`). `[, 5, 6]`, `[1,, 2]`, `[1, 2,]`, `f(x,)` and
`(a, b) in (xs, ys,)` are refused where they are written, naming the
list. A record type alone may end with a comma (§15.1), as its members
are declarations, one per line as often as not. `[]` is the empty list.

```text
v := [, 5, 6]                    # the list literal at line 1, col 6: a comma here opens the list before its first element; a list takes a value between each two commas and no comma before its first (polydat_grammar.md §1.4)
s := fold(for k in [1,, 2], u64_add(_, _), 0)   # … source `[1,, 2]`: the list `[1,, 2]` has an empty element: a list holds a value between each two commas, and no comma before its first element or after its last (polydat_grammar.md §1.4)
```

---

<a id="sec-literals"></a>
## 2. Literals

<a id="sec-int-literals"></a>
### 2.1 Integer literals

Decimal and `0x`/`0X` hexadecimal only (no binary or octal). An integer
literal has type `u64`, and a negated one (`-1`) type `i64`
(§[6.3](#sec-unary)), where nothing else types it. Where it is a value
of a declared type, it is a value of that type, any integer type whose
range holds it or any float type: as the starting value of a typed slot,
an extern's default (§[12](#sec-externs)) or a typed `shared` cell's
initializer (§[5.2](#sec-shared-typed)), and as an argument, in a call's
wire parameter (§[8](#sec-calls)) or a module's parameter
(§[13](#sec-modules)), of the type of the port or parameter it reaches.
A literal outside that type's range is refused when the program is
built, in the words of the range refusal (type_system.md §4).

```polydat
decimal := 1000
hexa := 0xFF
big := 4294967296
```

> **Gotcha — no underscore separators.** `1_000` does **not** lex as
> `1000`; it lexes as `1` followed by the identifier `_000`. Write
> `1000`.

<a id="sec-float-literals"></a>
### 2.2 Float literals

A digit run becomes a float only when a `.` is **followed by a digit**.
This is what disambiguates a float from a field access: `1.0` is the
float one; `1.foo` is `1` `.` `foo`; `.5` is `.` then `5`; `1.` is `1`
then `.`. Scientific notation (`1e10`, `2.5e3`, `3.14e-2`) is supported,
with or without a decimal point. Float literals have type `f64`, except
where a float literal, possibly negated, is a value of a declared float
type, `f16`, `f32` or `f64`: as the starting value of a typed slot
(§[12](#sec-externs), §[5.2](#sec-shared-typed)), and as an argument of
a port or a parameter of that type (§[8](#sec-calls),
§[13](#sec-modules)). A float literal is no value of an integer type.

```polydat
pi := 3.14
scaled := 1e10
small := 3.14e-2
tau := 6.283185307179586
```

<a id="sec-si-suffixes"></a>
### 2.3 SI suffixes on numbers

A numeric literal may carry an SI suffix, applied only when the
character after the suffix is not identifier-continuation:

| Class | Suffixes | Multiplier |
|---|---|---|
| Decimal | `K` `M` `G` `T` `P` | 10³ … 10¹⁵ |
| Binary | `Ki` `Mi` `Gi` `Ti` `Pi` | 2¹⁰ … 2⁵⁰ |
| Sub-unit | `m` `u` `n` | 10⁻³, 10⁻⁶, 10⁻⁹ |

The two-character binary forms are checked first (so `K` does not eat the
`K` of `Ki`). An SI value that is exactly integral collapses to a `u64`;
a sub-unit suffix promotes to `f64`.

```polydat
thousand := 1K
kibi := 1Ki
half_milli := 5m
integral := 1.5K
not_a_suffix := 1
distance_label := one_Kilometer
```

Here `1K` → `1000` (`u64`), `1Ki` → `1024`, `5m` → `0.005` (`f64`),
`1.5K` → `1500` (`u64`, integral). `1Kilometers` would lex as `1`
followed by the identifier `Kilometers` — the suffix only applies when
nothing identifier-like follows it.

<a id="sec-string-literals"></a>
### 2.4 String literals

Delimited by `"…"` or `'…'`; both kinds are ordinary string literals
(single quotes are **not** character literals — they are commonly used
for charset specs like `'0-9A-Za-z'`). Recognized escapes are `\n`,
`\t`, `\\`, and the active quote character; any other `\x` keeps the
backslash literally.

```polydat
greeting := "hello world"
charset := '0-9A-Za-z'
escaped := "line one\nline two"
quote := "she said \"hi\""
```

`{…}` placeholders inside a string are **interpolation**, desugared to a
`printf` call — see §[9](#sec-interpolation).

<a id="sec-array-literals"></a>
### 2.5 Array literals

`[e_1, …, e_n]` is a list, one meaning wherever it is written in an
expression. When each element is a literal (a number, possibly
negated, a string, or `true` or `false`), the list is a **constant**,
which the build folds. Its type is the list of its elements':

- `vec_str` when its elements are strings;
- `vec_bool` when they are `bool`s;
- `vec_f64` when one element is a float, the integers widened;
- `vec_i64` when they are integers and one is negated;
- `vec_u64` when they are integers none of which is negated, as an
  integer literal is a `u64` and a negated one an `i64`
  (§[2.1](#sec-int-literals)).

Where a list type is declared (a wire parameter of a list type, an
extern's default, a typed `shared` cell, a module's parameter), the list
is of that type instead, each element a value of its element type by
the rule of an argument's literal (§[2.1](#sec-int-literals)):
`extern v: vec_i32 = [1, 2]`, and `vec_dot_f32(v, [0.5, 0.25])`. An
empty list has no element to say its type and is refused where nothing
declares one. A list mixing strings, `bool`s and numbers is refused. A constant list parameter (`is_one_of`'s `allowed`, which
takes its values one constant at a time) takes a list literal's
elements, or a `const` bound to one, as it takes them written out:
`is_one_of(u, [1, 7])` is `is_one_of(u, 1, 7)`. A comprehension's source
and a predicate's `in` read the same list (§[16](#sec-for)).

```polydat compile
input cycle: u64
weights := [60.0, 20.0, 15.0, 5.0]
names := ["a", "b"]
counts := [3, -1, 7]
sizes := [3, 1, 7]
verdicts := [true, false]
```

`weights` is a `vec_f64`, `names` a `vec_str` and `counts` a `vec_i64`,
each a constant the build folds.

**A list of values computed per cycle.** When an element is any other
expression (a name, a call, an operator, a member, an index), the list
is computed per cycle: it lowers to the node that makes a list of its
elements, `vec_of_<t>(e_1, …, e_n)`, over each element's wire, and
the list is a wire like any other, which a binding, a wire parameter,
a module's parameter and an operand take. Its type follows the rule of
a constant list, read over the elements' types: `vec_bool` when every
element is a `bool`, `vec_str` when every element is a string, and,
over numbers, the list of their operator family (§[6.2](#sec-arithmetic)),
as `min` and `+` read them: `vec_f64` beside a float, `vec_i64` when
one is signed and `i64` holds the others (a constant `u64` among them),
and `vec_u64` otherwise, each element reaching the node through the
family's widening (`to_f64`, `to_i64`), which the build folds for a
literal. A list holds one kind, so `bool`s, strings and numbers do not
mix, and a `u64` the build does not know beside a signed integer is
refused as an operator over the two is. An element is one value: a
list, a record or a JSON value is no element.

A computed list is made into storage of its own node: on a compiled
engine the step writes the elements into a buffer it keeps, and
allocates nothing per cycle after its first; on the interpreter it
allocates the list it hands on. A place that takes only a constant, an
extern's default, a typed `shared` cell's start or a constant list
parameter, refuses a computed list, naming its first element that is
not a literal.

```polydat compile
input cycle: u64
extern rates: vec_f64 = [1.0, 1.25, 0.75]
n := vec_len(rates)
window := [n, 2]
mixed := [rates[0], 2]
truths := [n > 2, true]
labels := ["n={n}", "b"]
signed := [to_i64(n), -1]
p := stability_profile(rates, [n], buckets: 0)
```

`window` is a `vec_u64` of `n` and `2`, `mixed` a `vec_f64` (the `2`
widened), `truths` a `vec_bool`, `labels` a `vec_str` and `signed` a
`vec_i64`; `[n]` is the one scale `stability_profile` takes per cycle.

```text
w := [n, -1]                    # `[n, (-1)]` is over a u64 and an i64, and no integer type holds every value of both. …
w := [n, "a"]                   # a list literal holds numbers, strings or bools, one kind
w := [rates, 1.0]               # an element of a list is a number, a string or a bool, and `rates` is a vec_f64
extern v: vec_u64 = [n]         # a list literal here is a constant, fixed when the program is built, and its element `n` is not a literal; …
```

<a id="sec-bool"></a>
### 2.6 `true` and `false`

`true` and `false` are the boolean literals, a `bool` wherever they are
written: a binding (`x := true`), a `const`, an argument, a branch of
`if`, a tile hole (`${true}`), an extern's default and a `shared` cell's
initializer. Neither is a name: nothing is declared, bound or passed by
`true` or `false`. A `bool` value also comes from a comparison or a
logical operator (§[7](#sec-comparison)), and shows as `true` or `false`
wherever it is written out: JSON, CSV, a tile, text.

A `bool` takes the literals `true` and `false`, and no number, in every
place a literal fills one: an extern's default, a `shared` initializer,
a constant parameter, a wire argument and a module's parameter. `1` and
`0` are numbers there, and refused (`extern c: bool = 1`). Text is a
host's: a string literal default or initializer and a `name=value`
assignment convert to `bool` by the catalog's adapter from `str`, which
reads `true` and `false` in any case and `1` and `0`, the text a host
writes. A constant parameter takes no text.

```polydat compile
input cycle: u64
on := true
const off := false
either := if(cycle > 3, on, off)
```

---

<a id="sec-bindings"></a>
## 3. Bindings  **[↔ programmatic]**

The fundamental statement is a **binding**: a name `:=` an expression.
In this document a *cycle* is one write of the coordinate inputs by
`put_coordinates` (§[4](#sec-inputs)), and a *per-cycle* value is one that
may differ from one cycle to the next. A bare binding, one without a
modifier (§[5](#sec-modifiers)), is **per-cycle**: it is re-evaluated
at the first read after an input it depends on is written, so it may
take a new value every cycle.

```polydat compile
input cycle: u64
hashed := hash(cycle)
user_id := mod(hashed, 1000000)
```

This is the minimal program: it takes a cycle coordinate and returns a
bounded id. Its projection is byte-for-byte the same as the source (no `BinOp`, no interpolation, no
float to canonicalize). It is verified end-to-end — built both from this
source and from a hand-constructed AST — in
[the programmatic guide](polydat_grammar_programmatic.md#p-minimal).

A binding may read a binding or an extern declared below it. The
compiler lowers the declaration first, so the reader knows the type it
reads exactly as it would above it: `y := !x` above `x := a > 1` is the
logical negation of a `bool`, and `n := s && 1` above `s := "on"` reads
a string's truth. The outputs keep the order they are written in.
Bindings that read each other in a cycle (`a := b + 1`, `b := a + 1`)
have no value to start from, and are refused when the program is built,
naming each binding of the cycle.

<a id="sec-destructuring"></a>
### 3.1 Tuple-destructuring bindings  **[↔ programmatic]**

A multi-output node call binds to a parenthesized target list. The
binding operator is still `:=`. A call of a node or module with several
outputs answers a record of them (§[8.1](#sec-records)), and
destructuring binds a record's members by position, of any record
expression: a call, a record binding, a member that is a record.

```polydat compile
input cycle: u64
(region, store, tx) := mixed_radix(cycle, 50, 200, 0)
region_id := mod(hash(region), 10000)
store_id := mod(hash(interleave(region, store)), 100000)
```

`mixed_radix` decomposes a flat cycle into positional digits; a trailing
radix of `0` means unbounded. Paired AST builder:
[programmatic guide](polydat_grammar_programmatic.md#p-destructure).

---

<a id="sec-inputs"></a>
## 4. Inputs

`input name: type` declares a per-cycle coordinate slot driven by
`put_coordinates`. A coordinate is one of two kinds
([input_variance.md](input_variance.md) §3):

- A **`u64` coordinate**, declared with no type or with `u64`. The
  annotation is **optional**; written, it documents the declaration and
  changes nothing. `put_coordinates` positions it with one `u64`.
- A **register coordinate**, declared with a register type: `reg128` or
  one of the `reg_*` lane views (§[15](#sec-types)). It holds one
  128-bit register word under that view, and `put_coordinates` positions it
  with two `u64` values, the low limb then the high. It is the packet
  of an explicit register graph
  ([simd_isa_autopromotion.md](simd_isa_autopromotion.md) §5).

A coordinate holds no value of another type. Any other annotation
(`input d: u8`, `input d: f64`, `input d: u128`, `input d: str`,
`input d: dyn`) is refused when the program is built, naming the input
and the type: a reader typed by it would take the coordinate's words
for a value of that type. A program that wants a coordinate as another
type converts it (`d8 := __u64_to_u8(d)`, which fails on a value past
the type's range), and a value of another type that a host writes by
name is an `extern` (§[12](#sec-externs)). The parser accepts any type
keyword here; the refusal is the compiler's.

```polydat
input cycle: u64
input thread
input packet: reg_i32x4
```

A name a program's bindings read and no statement of it declares (not
an `input`, an `extern`, a binding, a cursor, a module or a tile) is a
`u64` coordinate input the host writes, whether or not the program
declares other inputs: the bind pass discovers it by collecting free
names ([graph_compiler.md §2](graph_compiler.md)), so `y := hash(cycle)`
is a complete program with one coordinate input, and `input cycle: u64`
beside `y := hash(cycle) + seed` has two, `cycle` and `seed`. An `input`
line declares the same slot explicitly, which is useful where the intent
or the type matters to a reader. In both cases the host boundary applies
the same check: a host that fails to supply an inferred slot gets a
reported mismatch, not a default. Under `pragma strict` (the strict
compile flag) a program declares every input, and a name read and
declared nowhere is refused, naming it.

That holds for a top-level program, which has no parent. A body
(§[16](#sec-for)) has a parent scope: a name it reads is the parent's
(§[18.3](#sec-axiom-statements), G1), and one the parent does not have is
refused as an unknown wire. A scope module built under a parent
(`SubcontextBuilder::under`, `ScopeKernel::subcontext_builder`,
`PolydatMatter::build_under`, an op template's result bindings;
[subcontext_construction.md](subcontext_construction.md) §2.5) has a
parent too, and reads by the same rule. A name it reads and does not
declare is the parent's value, through an extern of the name typed as
the parent has it, which the binder fills when the module is
instantiated; a coordinate of the parent (`cycle`) is the module's own
coordinate of that name, which `put_coordinates` positions, as a `for`
body has its own `cycle`. A name neither the module nor the parent
declares is refused when the module is built, naming the name, the
binding that reads it and where, and the nearest known name:

```text
compile error: `sede` read by `y` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; did you mean `seed`?; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it
```

A record of the parent is read in the module as the parent reads it
(§[8.1](#sec-records), [type_system.md](type_system.md) §8.5): `b.lo`,
`deep.inner.a`, `p.xs[1]`, `for x in p.xs`, `{b.lo}` in a `where`
predicate, `0..b.hi`, `${b.lo}` in a tile, and the whole record where one
is read (`step(b, x)`, a `fold`'s start, `c := b`). The parent reports
each member by its dotted name (`b.lo`, the wire `b__lo`), and the module
reads each member it reads through an extern of that name, typed as the
parent has it. A member the record lacks is refused naming the members it
has:

```text
compile error: `b.nosuch` at line 1, col 6: `b` has members `lo`, `hi`, and no member `nosuch`
```

A module that is to supply a name itself declares it, with an `input`,
an `extern`, or a binding, and reads it as its own. A host whose module
is to take such names as a program does builds it with
`SubcontextBuilder::infer_coordinates(true)` (`CompileOptions`'s
`infer_coordinates`): a name neither the module nor the parent declares
is then the module's own `u64` coordinate, by this section's rule for a
program, whether or not the module declares other inputs, and a name the
parent declares is still the parent's. `strict` refuses it either way.

The compiler treats `cycle` like any other name. It is the
conventional name of the primary coordinate, the one a host advances,
and the examples use it for that reason. A program may
name its coordinates anything, take several, or take one and decompose
it (§[3.1](#sec-destructuring)).

<a id="sec-input-tuple"></a>
### 4.1 Tuple input form

`input (a: T, b: T, …)` is sugar that **desugars at parse time** into N
separate `InputDecl`s. The empty form `input ()` is rejected.

```polydat compile
input (cycle: u64, thread: u64)
combined := interleave(cycle, thread)
row_key := mod(hash(combined), 1000000)
```

> **Projection note.** Because the tuple form desugars to N decls, this
> program projects back as two lines —
> `input cycle: u64` / `input thread: u64` — not as the tuple. That is
> the canonical form, and the round-trip is still idempotent. The
> [programmatic builder](polydat_grammar_programmatic.md#p-tuple-input)
> constructs the two `InputDecl`s directly, matching the projection.

---

<a id="sec-modifiers"></a>
## 5. Binding modifiers — `const`, `shared`, `volatile`

A binding may be prefixed by one or more **wire modifiers**, in any
order. A modifier declares the binding's *lifecycle*: when its value is
computed and how long it is kept. The compiler checks the declaration
against the chain of wires the binding reads; it does not infer the
lifecycle from them (G-axiom **G2**, §[18](#sec-gaxioms)). In the
table, a *scope* is the top-level program or one `for` body
(§[16](#sec-for)), and a scope is *activated* when it starts: once for
the top-level program, and once per tuple for a `for` body.

| Modifier | Meaning |
|---|---|
| `const` | Evaluated at kernel initialization: once when the scope's kernel is initialized, from its inputs as they are then, and fixed for the kernel's life. A literal right-hand side folds at build. Cannot be shadowed by an inner scope. |
| `shared` | A mutable cell that propagates upward to the enclosing scope after a `for` traversal body. Last-write-wins by default. |
| `volatile` | Forced Dynamic and re-evaluated at every read that reaches it: excluded from compile-time folding and from program-identity hashing, and never cached from one read to the next. |

```polydat compile
input cycle: u64
const base := 42
const seed := hash(base)
shared error_budget := 100
volatile attempt := mod(hash(cycle), 8)
user_id := mod(hash(cycle), 1000000)
```

`base` has a literal right-hand side and folds at build. `seed` is
evaluated when the kernel is initialized; its expression reads only
`base`, so its value is the same in every kernel. `user_id` varies per
cycle, and `attempt` is evaluated again at every read.

A `const` may not read a coordinate, directly or through plain
bindings, since a coordinate advances every cycle; that is a compile
error. A `const` may read an extern: the extern's value at
initialization is the const's value, and a later write to the extern
does not change it until the host calls `Kernel::init`
([Evaluation Model](evaluation_model.md), "Const Binding Contract").

<a id="sec-modifier-combos"></a>
### 5.1 Valid and rejected combinations

`shared volatile` is a valid combination. Two combinations are
**rejected at parse time** because their modifiers contradict each
other. `const volatile` pairs a value evaluated once per kernel with one
evaluated at every read. `shared const` pairs a value fixed for the
kernel's life with a register that other scopes write. A **duplicate
modifier** is rejected as well. A `const` whose expression reads a
volatile wire or a nondeterministic node is valid: it captures that
value once, at initialization.

A `shared` binding's starting value may be any expression that reads no
coordinate. The declaring scope evaluates it once, at initialization,
and a scope that attaches to the register does not evaluate it again
([Scope Model](scope_model.md) §6).

```text
const volatile x := 1       # REJECTED: contradictory modifiers
const const y := 2          # REJECTED: duplicate modifier
shared const z := 100       # REJECTED: contradictory modifiers
shared w := hash(42) % 10   # OK: starting value computed at initialization
```

> There are no `init` or `final` modifiers; `const` covers both roles,
> and the language does not add them. A `const` is evaluated at kernel
> initialization, which is the `init` role, and its value is fixed for
> the kernel's life, which is the `final` role; over a volatile
> expression the same rule makes it a capture, such as
> `const session_start := current_epoch_millis()`.

<a id="sec-shared-typed"></a>
### 5.2 Typed shared cells — `shared x: T := …`

A `shared` binding may carry a type annotation between the name and
`:=`. The annotation pins the cell's type for the cell's lifetime
([Scope Model](scope_model.md) §6.1: a cell keeps one `PortType` and a
write never changes it), so the cell's type does not depend on literal
inference (`1` versus `1.0`). A literal initializer is a value of the
annotated type by the rule of an extern's default (§[12](#sec-externs)):
an integer literal, possibly negated, of any integer or float type, a
float literal, possibly negated, of any float type, a string literal of
`str`, `true` or `false` of `bool`, and a list literal of a list type
(§[2.5](#sec-array-literals)). A literal outside a narrow type's range
is refused at the build, as an extern's default is (`shared s: u8 :=
256`). A computed initializer has the type of its expression, which
reaches the annotated type by the language's one widening relation
(type_system.md §3, "The widening relation"), as a wire reaches a port:
`shared c: u64 := e` over a `u8` extern starts at `e`'s value as a
`u64`, and `shared c: u64 := cycle > 0`'s `bool` is `0` or `1`. An
initializer of a type that does not widen to the annotation (a `u64`
for an `i64`, an `f64` for a `u64`, a number for a `bool`) is a compile
error at the declaration, naming the initializer and both types. The annotation is accepted **only** on `shared` bindings,
because only a `shared` binding has a cell whose type an annotation can
pin; on any other binding it is a parse error pointing at
`extern name: T = …` as the typed-slot form. The annotation is part of
the canonical projection. A record type, written out or by its alias
(§[15.1](#sec-record-types)), makes the binding one cell per member
(type_system.md §8.3): `shared w: Welford := start(0.0)` is the cells
`w.n`, `w.mean` and `w.m2`, each starting at that member of the
starting value, which must be a record of the annotated type.

```text
shared total: f64 := 0          # a float cell, initialised from an integer literal
shared level: u8 := 255         # a u8 cell
shared delta: i64 := -1         # an i64 cell
shared status: str := "init"
shared limit: u64 := "5"        # text converted by the catalog, as a default's is: 5
shared small: u8 := 256         # REJECTED at the build: value 256 exceeds u8::MAX (255)
shared ratio: f32 := 1e300      # REJECTED at the build: value 1e300 out of f32 range [...]
const scale: f64 := 1           # REJECTED: annotation only on `shared`
shared count: u64 := 1.5        # REJECTED: initializer does not match the annotation
shared flag: bool := 1          # REJECTED: an integer literal is not a value of type bool
shared d: i64 := 2 - 7          # REJECTED: `(2 - 7)` is a u64, which does not widen to i64
```

A literal initializer is a value of the annotated type by the rule of
an extern's default (§12): one rule for a starting value written as a
literal, text included, so a `shared` cell and an extern take the same
literals and refuse the same ones in the same words.

---

<a id="sec-expressions"></a>
## 6. Expressions and operators

There is one expression grammar, used identically for a four-character
expression and a two-hundred-line kernel (G-axiom **G6**). The non-sugar
constructors are: identifier, integer literal, float literal, string
literal, `true` and `false`, array literal, call, field access, member
access (§[8.1](#sec-records)), the `as` cast (§[10](#sec-casts)), and
the `for` expression (§[16](#sec-for)). Three
**sugar** forms — binary operator, unary negation (`-`), and `!`, which
is bitwise NOT or logical negation by its operand's type
(§[6.3](#sec-unary)) — desugar to calls, as does the block form of `if`
(§[7.1](#sec-if-block)). The library node each one builds is the
library's whatever the program names a module: a module called
`truth`, `bool_and` or `select_u64` does not change what `if`, `&&`,
`||` or `!` mean. The postfix index and slice (§[6.4](#sec-index)) are
rewritten by the parser to the calls they spell, `vec_at(x, i)` and
`vec_slice(x, lo, hi)`, and resolve as those calls written out do.

<a id="sec-precedence"></a>
### 6.1 Precedence and associativity

Loosest to tightest; all left-associative except `**`:

```text
||                     (lowest)
&&
== !=
< > <= >=
|
^
&
<< >>
+ -
* / %
**                     (RIGHT-associative)
postfix  as <type>     (binds to the operand it follows; chains left-to-right)
unary - !              (- = arithmetic negate; ! = NOT by type, §6.3)
postfix  . [i] [a..b]  (tightest: member, index and slice, §8.1, §6.4)
```

So `a > b && c > d` parses as `(a > b) && (c > d)`; `a + b < c * d` as
`(a + b) < (c * d)`; `a + b as u64` as `a + (b as u64)`; and `2 ** 3 ** 2`
as `2 ** (3 ** 2)` (right-associative).

<a id="sec-arithmetic"></a>
### 6.2 Arithmetic

An operator computes in the **family** of its two operands' types, and
lowers to that family's node:

| Operands | Family | `+ - * / %` | `& \| ^` | Comparisons |
|---|---|---|---|---|
| unsigned integers (`u64`, `u32`, `u16`, `u8`) and `bool`s, in any mix | `u64` | `u64_add` … `u64_mod` | `u64_and`, `u64_or`, `u64_xor` | `u64_eq` … `u64_ge` |
| integers `i64` holds (`i64` … `i8`, `u32` … `u8`, `bool`), one of them signed | `i64` | `i64_add` … `i64_mod` | `i64_and`, `i64_or`, `i64_xor` | `i64_eq` … `i64_ge` |
| a float (`f64`, `f32`, `f16`) beside any number | `f64` | `f64_add` … `f64_mod` | refused | `f64_eq` … `f64_ge` |
| a `u64` beside a signed integer | none | refused | refused | refused |
| a 128-bit integer (`u128`, `i128`) beside anything | none | refused | refused | refused |

Every unsigned integer kind is carried as the same word, and every
signed one as the same two's complement word (type_system.md §1.1), so
an operand reaches its node's port through the catalog's exact widening,
a copy of the word, and the node runs natively: `d + cycle` with
`extern d: u8 = 5` is the `u64` `5`, `a + b` over an `i64` and a `u32`
is an `i64`. A `bool` operand is the number `0` or `1` (type_system.md
§1.4), so `count := (x > 1) + (y > 1)` counts. A `u64` beside a float is
widened by an inserted `to_f64`; any other integer beside a float
through the catalog's widening to `f64`. `+` with a `str` operand on
either side is concatenation (`str_concat`), and a chain of them is one
call. `**` is always `pow` (`f64`).

A call operand is of the type its node answers. A pass-through, whose
answer is the argument it hands on (`default_or`, `log_info`), is of
that argument's type, so `default_or(vec_mean(s), 0.0) * k` over an
`f64` `k` is an `f64` product.

No integer type holds every value of both a `u64` and a signed integer,
so an operator over the two is refused when the program is built,
naming the expression and both types: `a + cycle` over an `i64` `a` is
`` `(a + cycle)` is over a u64 and an i64, and no integer type holds
every value of both ``. The exception is a `u64` whose value is known when the
program is built and that `i64` holds, a literal or a `const`: it is
that `i64`, so `a - 1` and `a * k` (`const k := 3`) are `i64` arithmetic.
Convert the other kind explicitly: `to_i64(x)` (which fails above
`i64::MAX`), or `x as f64`. A 128-bit integer has no operator node, and
is refused the same way.

The `i64` forms wrap as the `u64` ones do. `i64_div` and `i64_mod` round
toward zero, the remainder taking the dividend's sign, and answer `None`
for a zero divisor and for `i64::MIN` by `-1`, whose quotient `i64` does
not hold (none_semantics.md, "Nodes that answer None").

**A fold that wraps is a warning.** The `u64` and `i64` sums,
differences and products wrap, on every engine, whatever their operands.
When the build folds one over values it knows when the program is built,
a literal, a `const`, or an expression of those, and the result wraps,
the program builds with the wrapped value and the build warns, naming
where the operation is written, its operands' values where they are not
what is written, the wrapped result and its type, and either the signed
form to write, for a `u64` difference below zero, or what the exact
result is past. The operators `+`, `-`, `*` and unary `-` (§[6.3](#sec-unary)),
and `sum` and `product`, which take their operands' family as an
operator does, are reported, in a binding, a `const`, a module body, a
tile's hole, a `for` body, and a comprehension source the build
evaluates, a range's bound among them:

```text
input cycle: u64
const a := 0
x := 0 - 5        # warning: binding `x`: `0 - 5` at line 3, col 6 wraps to 18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a signed value
y := a * 2 - 1    # warning: binding `y`: `(a * 2) - 1` at line 4, col 6, which is `0 - 1`, wraps to 18446744073709551615 as u64; write `-1` or `to_i64(a * 2) - 1` for a signed value
m := 18446744073709551615 + 1    # … wraps to 0 as u64; the sum, 18446744073709551616, is past u64::MAX
for k in (0 - 5)..10 { v := k }  # warning: clause `k in (0 - 5)..10`: `0 - 5` at line 6, col 1 wraps to …
```

The warning is on the tree's compile ledger
(`CompileLedger::build_warnings`, a `BuildWarning::WrappingFold`) and in
the event log (`CompileEvent::WrappingFold`, at warning level), and the
binary prints it as it prints a comprehension's warning
(comprehension_forms.md §5.8). A strict compile (`CompileOptions::strict`,
`--strict`) refuses the program instead, with the same text after
`strict mode: `, as it refuses the build's other warnings. An operation
over a value known only at run time, an input, an extern, a `for`
element, wraps silently, as it always has, and folds nothing at build.
The explicit node forms are how a program asks for the wrapping result,
and are not reported: `u64_sub(0, 5)`, `i64_mul(a, b)`, `sum_u64(…)`
and `product_i64(…)` are the wrapping operations by name, as the
checked forms (`checked_sub`, `checked_add`, `checked_mul`) are the
exact ones that answer `None`.

The bitwise operators (`& | ^`) between two `bool`s are the logic nodes
`bool_and`, `bool_or` and `bool_xor`, a `bool`. Over a float they
desugar to the `u64` node, so the float is wired to a `u64` port and the
wire fails to resolve — a compile error naming both types, never a
silent reinterpretation of the float's bits. A shift (`<< >>`) is of the
family of the value it shifts, by an unsigned count: `u64_shl` and
`u64_shr` (logical) over an unsigned integer or a `bool`, `i64_shl` and
`i64_shr` (arithmetic, so `-8 >> 1` is `-4`) over a signed one. Prefix
`-` and `!` are decided by their operand's type (§[6.3](#sec-unary)).

The library's `min` and `max` take one or more arguments and choose
their form by the family of all of them, as an operator does: `min_u64`
over unsigned integers and `bool`s, `min_i64` over integers `i64` holds
with one of them signed (a `u64` constant `i64` holds among them),
`min_f64` beside a float, and the same for `max`. So `min(a, b, c)` over
`i64`s is an `i64` and `max(f, n)` over an `f32` and a `u8` an `f64`. A
`u64` beside a signed integer and a 128-bit integer are refused as for
an operator, and `min()` and `max()`, the least and greatest of no
values, are refused. `min_f64` and `max_f64` are IEEE 754 `minimum` and
`maximum`: a NaN argument makes the answer NaN, and `-0.0` is below
`0.0`. Each form runs in native code. A host's call of `min` or `max` by
name (`build_node`, `registry::resolve_call`) follows the same rule over
its wires' types and is refused in the same words; only a program's call
can read a `u64` constant as signed. A module the program defines named
`min` or `max` takes its calls, and is typed as it declares its output.

Widening is the only implicit numeric conversion. An adapter the
assembler inserts between a wire and a port of another type is logged
at advisory level (`TypeWidening`), so an author reviewing a module can
find those; the `to_f64` an arithmetic operator inserts for its own
`u64` operand is part of the operator's desugaring and is not logged. The reverse direction is never implicit: narrowing an
`f64` to a `u64` takes a named cast function, because the rounding is
the author's choice to make (§[10](#sec-casts)).

```polydat compile
input cycle: u64
a := hash(cycle)
sum := a + 7
masked := a & 0xFF
shifted := a >> 3
power := 2 ** 10
```

Projected, the binops are fully parenthesized: `sum := (a + 7)`,
`masked := (a & 255)`, `power := (2 ** 10)`. (Note `0xFF` projects as its
decimal value `255` — the projector emits a canonical integer.)

<a id="sec-unary"></a>
### 6.3 Unary `-` and `!`

`-x` follows the families of §[6.2](#sec-arithmetic), by the type of
`x` as the compiler infers it:

| Operand | `-x` is | Result |
|---|---|---|
| a signed integer (`i64` … `i8`), an unsigned one of at most 32 bits (`u32`, `u16`, `u8`), or a `bool` | `i64_neg(x)`, the operand widened exactly | `i64` |
| a `u64` whose value is known when the program is built and `i64` holds: an integer literal, a `const` | `i64_neg(to_i64(x))`, folded when the program is built | `i64` |
| any other `u64` | refused when the program is built, naming the operand: no integer type holds the negation of every `u64` | |
| a float (`f64`, `f32`, `f16`), and a value with no number, whose wire the port converts or refuses | `f64_neg(x)`, its sign bit flipped (native `fneg`), a narrow float widened to `f64` first; folded when the program is built over a literal | `f64` |
| a 128-bit integer | refused when the program is built | |

So `-5` is the `i64` `-5`, and `a + -1` over an `i64` `a` is `i64`
arithmetic. `i64_neg` wraps as `i64_sub` does: the negation of
`i64::MIN`, which `i64` does not hold, is `i64::MIN`, and a build that
folds it over a value it knows warns as it does for a sum that wraps
(§[6.2](#sec-arithmetic)). `cycle + -1` is a
`u64` beside a signed integer, and is refused (§[6.2](#sec-arithmetic));
write `cycle - 1`. A float's negation flips its sign and nothing else:
`-0.0` is `-0.0`, the negation of a `0.0` wire is `-0.0`, a NaN's sign
flips, `-inf` is the negative infinity, and `-4.0` is the literal `-4.0`,
folded when the program is built. A negated literal in a call's wire
argument follows the same rule: `-2` is the `i64` `-2` where nothing
else types it (`type_of(-2)` is `"i64"`, `printf("{}", -2)` is `"-2"`),
and a value of the port's type where it reaches a typed port and is one
(`pow(x, -2)` is the `f64` `-2.0`, `i64_add(a, -2)` the `i64` `-2`,
§[8](#sec-calls)); a negated literal outside the port's range
(`hash(-2)`, whose port is a `u64`) is refused. A negated literal in a
constant parameter is the literal the parameter reads (`lerp(u, -10.0,
10.0)`).

`!x` is decided by the type of `x`, as the compiler infers it, through
names too:

| Operand | `!x` is | Result |
|---|---|---|
| `bool` | logical negation, `bool_not(x)` | `bool` |
| an unsigned integer (`u64`, `u32`, `u16`, `u8`) | bitwise NOT, `u64_not(x)` | `u64` |
| a signed integer (`i64`, `i32`, `i16`, `i8`) | bitwise NOT, `i64_not(x)` | `i64` |
| a float (`f64`, `f32`, `f16`) | the negation of its truth, `x == 0.0` | `bool` |
| any other type (`str`, `bytes`, `json`, a vector, …) | the negation of its truth, `bool_not(truth(x))` | `bool` |
| a 128-bit integer | refused when the program is built | |

A comparison is a `bool`, so `!(x > 1)` is true exactly when `x > 1` is
false, and `flag := x > 1` then `!flag` is the same. An integer keeps the bitwise
NOT it always had, and an integer read for its truth is written
`x == 0`. A float's `!` follows the truth rule (§[7.2](#sec-truth)):
`!0.0` and `!-0.0` are true, `!NaN` false. A `None` operand makes `!x`
`None` (none_semantics.md Rule 1).

```polydat
delta := -100.0
bits := !0
```

`delta` projects as `(-100.0)` and `bits` as `(!0)`, the `u64`
`18446744073709551615`.

---

<a id="sec-index"></a>
### 6.4 Indexing and slicing

A list-valued expression is indexed by a postfix `[i]` and cut by a
postfix `[lo..hi]`. Each is sugar for the list node it names, as an
operator is for its node, and the parser writes the call in its place:

| Written | Is | Answers |
|---|---|---|
| `x[i]` | `vec_at(x, i)` | the element at `i`, or `None` past the end |
| `x[lo..hi]` | `vec_slice(x, lo, hi)` | the elements at `lo` up to, not including, `hi` |
| `x[lo..=hi]` | `vec_slice(x, lo, hi + 1)` | the elements at `lo` through `hi` |
| `x[lo..]` | `vec_slice(x, lo, 18446744073709551615)` | the elements from `lo` to the end |
| `x[..hi]`, `x[..=hi]`, `x[..]` | the same, from `0` | |

`x` is any expression that is a list: a name, a call, a record's
member (`p.stable[0]`, `stability_profile(w, [6]).center[0]`), a list
literal (`[a, b][1]`), or an index's or slice's result (`x[1..3][0]`).
The postfix binds as a member access does, tighter than a unary
operator (`-x[0]` is `-(x[0])`), and chains left to right with `.`.
`vec_at` and `vec_slice` resolve by the list's lane, so `x[i]` over a
`vec_bool` is `vec_at_bool` and answers a `bool`
([library_catalog.md](library_catalog.md), "One name per operation").
The rewrite is the call written out, so it resolves as that call does:
a program that defines a module of its own named `vec_at` or
`vec_slice` calls that module by `x[i]` or `x[lo..hi]`, as a program's
module shadows a library node of its name for every call of the name
([module_system.md](module_system.md) §2), and the pretty-printer
writes either as the call.

**Out of range.** The two forms keep the list families' one rule: an
element that does not exist is `None`, and a sub-list holds the
elements that exist in its range, so it always exists, as a count of
nothing is `0`. `x[i]` past the end is `None`, which propagates to what
reads it (`default_or(x[i], d)` names a fallback). A slice's `hi` past
the end is the end, and a range that starts at or past its end is the
empty list, so `x[2..10]` of a five-element list is its last three,
and `vec_len(x[lo..hi])` says how many positions the list had. The
positions are `u64`s; an `..=` whose last position is `u64::MAX` wraps
to an empty slice, as `hi + 1` does.

**Statement boundaries.** The lexer gives the parser no line ends, so
a `[` indexes what precedes it only on the same line, as a call's `(`
follows its name only on the same line; a `[` that opens a line opens
a list literal there. Inside the brackets, `..` is a slice's range and
never a member access: `.` followed by `.` is the range, and `x[a..b]`
reads `a`, the range, then `b`. A list literal as an argument (`f(a,
[1, 2])`) follows a comma, which no expression ends with, so it is a
list; written after an expression on the same line (`f(a [1])`) it is
that expression's index.

```polydat compile
input cycle: u64
extern rates: vec_f64 = [1.0, 1.25, 0.75, 1.5, 1.0]
p := stability_profile(rates, [2, 4])
first := rates[0]
newest := rates[vec_len(rates) - 1]
past := rates[9]
middle := rates[1..3]
through := rates[1..=3]
rest := rates[3..]
head := rates[..2]
short := rates[3..10]
settled_small := p.stable[0]
centre := stability_profile(rates, [5]).center[0]
neg := -rates[1]
chained := rates[1..4][0]
pair := [first, newest][1]
```

`past` is `None`; `short` is the last two elements, `[1.5, 1.0]`. In a
comprehension's source the same text names the same list: `for x in
rates[1..3]` binds each of its elements (§[16.3](#sec-for)).

---

<a id="sec-comparison"></a>
## 7. Comparisons and logical operators

<a id="sec-comparison-table"></a>
A comparison (`== != < > <= >=`) produces a `bool`, and reads its
operands by one table, the same in a statement and in a comprehension
predicate (§[16.2](#sec-for-sources)). A value is of one **kind**: a
number (every integer and float type), a `bool`, a string, a JSON value,
a byte string, or a list of one type.

| Operands | `==` `!=` | `<` `<=` `>` `>=` |
|---|---|---|
| two numbers | the `f64_*`, `i64_*` or `u64_*` form of their family (§[6.2](#sec-arithmetic)) | the same |
| two `bool`s | `bool_eq`, `bool_xor` | `false < true`, the `u64` form over `0` and `1` |
| two strings | `str_eq`, `str_ne` | `str_lt`, `str_le`, `str_gt`, `str_ge`, by their bytes |
| two JSON values | `json_eq` by value (`1` equals `1.0`; an object's keys in any order), `!=` its negation | refused |
| two byte strings | `bytes_eq`, `!=` its negation | refused |
| two lists of one type | `vec_eq_<t>`, element by element, a float as an IEEE number; `!=` its negation | refused |
| values of two kinds | never equal: refused when the program is built | refused |

So an `i64` beside a `u32` compares as signed integers, a `u64` beside a
signed integer is refused as an operator over them is, and strings order
as `vec_min_str` orders them. Values of two kinds are never equal: in a
statement both kinds are known when the program is built, so a
comparison of them, whose answer is known then, is refused, naming both
types (`"7" == 7` compares a `str` with a `u64`). A string is read as a
number, or a number written as text, only by a conversion the program
writes: `s as u64 == 7`, `x as str == "7"`. A `bool` is not a number to
a comparison: `flag == 1` is refused, and `flag == true` or
`flag as u64 == 1` is meant. In a predicate an element's kind is known
per tuple, and a comparison of two kinds is `false` (`!=` `true`), as
§16.2 says. A `bool` is carried as the word `0`
or `1`, so native code compares exactly as it did when a comparison
answered a `u64`, and a `bool` is a number wherever arithmetic or a
port wants one, through the catalog's exact widening (type_system.md
§1.4): `(x > 1) + (y > 1)` and `u64_add(x > 1, 1)` are `0` or `1`.
Written out, in JSON, CSV, a tile,
`printf`, an interpolation or `type_of`, it is `true` or `false`, and
its type is `bool`. Every library node whose answer is a truth value
answers a `bool` the same way, `vec_contains_<t>`, `vec_set_eq_<t>`,
`vec_eq_<t>`, `regex_match`, `fair_coin`, `unfair_coin`, `n_of`,
`is_stable` and `stability`'s `stable` among them
([library_catalog.md](library_catalog.md), "Truth-valued nodes answer
`bool`"), so `!vec_contains_i32(v, x)` is the logical negation and
`if(vec_contains_str(s, k), a, b)` reads it as written.

The logical operators `&&` and `||` are **eager** (no short-circuit —
both sides always evaluate): each operand is reduced to its truth, a
`bool`, by the one truth rule (§[7.2](#sec-truth)), and the two are
combined with `bool_and`/`bool_or`, so the result is a `bool`. An
operand of any type has a truth, so `name && count` tests a string and
a number. Either operand `None` makes the result `None`
(none_semantics.md Rule 1).

```polydat compile
input cycle: u64
x := hash(cycle)
big := x > 1000000
in_band := (x > 100) && (x < 1000000)
flag := (x == 0) || big
```

`big` projects as `(x > 1000000)`; `in_band` as
`((x > 100) && (x < 1000000))`; `flag` as `((x == 0) || big)`.

The built-in `if(cond, a, b)` is a compiler intrinsic (a closed
parse-time form, G-axiom **G6.i**) lowering to
`select_u64/i64/f64/str/bool`, each a name overloaded on its condition's
type: the `_on_bool` form for a `bool` condition, the `_on_u64` form
for an unsigned integer one, so each reaches its form as written. Like
the logical operators it evaluates **both** branches. The select is
`select_str` when either branch is a string, `select_bool` when both
are `bool`s, so `if(c, x > 1, y > 2)` is a truth value, and otherwise
the select of the branches' family, as an arithmetic operator's
(§[6.2](#sec-arithmetic)): `select_f64` beside a float, a `u64` branch
widened through `to_f64`; `select_u64` over unsigned integers and
`bool`s, each reaching it through the exact widening; `select_i64` over
signed integers, beside unsigned ones `i64` holds. Branches of a `u64`
and a signed integer, or of a 128-bit integer, are refused, as the
operators over them are. Two branches of one type with no number, JSON,
bytes or a list of any type, are `select_value`, which carries the
branch's value as it is over the condition's truth, a `bool`
(`if(c, doc, other_doc)` is a `json`); branches of two such types, or of
such a type and a number, have no type in common and are refused,
naming both. Native code runs `select_bool` and `select_i64` as the
`u64` select, a `bool` being the word `0` or `1` and an `i64` its two's
complement word.

The library's `select(cond, if_true, if_false)`, which a program calls
by name, is overloaded on its condition the same way: `select_on_u64`
for an unsigned integer condition and `select_on_bool` for a `bool`,
such as `unfair_coin`'s, so neither is converted before it is read.
The condition is a value of any type, read for its truth by the one
rule (§[7.2](#sec-truth)): a true one selects `a`, a false one `b`, and
a `None` one makes the result `None`. A program's call of `select`,
`select_u64`, `select_f64` or any selection overloaded on its condition
so reads a condition that is not an unsigned integer or a `bool`
through `truth(x)` (an `f64` as `x != 0.0`), and builds the `_on_bool`
form: `select(s, 1, 2)` over a string selects `1` for `"on"`, and
`select_u64(f, 1, 2)` over an `f64` reads `f`'s truth, `NaN` true.

```polydat compile
input cycle: u64
optimize_for := "LATENCY"
latency_factor := 1.5
recall_factor := 9.5
overscan := if(optimize_for == "LATENCY", latency_factor, recall_factor)
```

<a id="sec-if-block"></a>
### 7.1 The block form — `if cond { a } else { b }`

The same intrinsic has a block spelling. The parser rewrites
`if <cond> { <then> } else { <else> }` to `if(cond, then, else)` before
anything else sees it, in the same way `a + b` becomes `u64_add(a, b)`,
so branch-type dispatch, the `u64`→`f64` widening, and the `select_*`
node are identical between the two spellings: one construct, two ways
to write it. `else if` chains by recursion, so
`if a { 1 } else if b { 2 } else { 3 }` is `if(a, 1, if(b, 2, 3))`. The
block form is an expression and composes like one
(`scaled := 1 + if hot { 10 } else { 0 }`).

```polydat compile
input cycle: u64
n := 12
out := if n > 0 { 100 } else { 7 }
```

```polydat compile
input cycle: u64
n := 5
out := if n > 10 { 1 } else if n > 3 { 2 } else { 3 }
```

```polydat compile
input cycle: u64
s := "LATENCY"
out := if s == "LATENCY" { "fast" } else { "thorough" }
```

Two rules follow from Polydat being a dataflow language:

- **`else` is mandatory.** A Polydat expression always produces a value
  and there is no unit type, so a one-armed `if` would have no result on
  the false path. A missing `else` is a parse error.
- **The braces are not a guard.** Both branches always evaluate, so
  `if n > 0 { total / n } else { 0 }` does *not* protect the division;
  write `total / max(n, 1)` instead. The block form looks imperative;
  the semantics remain dataflow.

> **Projection note.** The block form projects as the canonical call
> form: `out := if((n > 0), 100, 7)`. The round-trip is idempotent from
> there.

<a id="sec-truth"></a>
### 7.2 Truth

One rule decides a value's truth everywhere the language reads one:
the condition of `if(…)` and of the block form, the condition of a
selection called by name (`select`, `select_u64`, …), the operands of
`&&` and `||`, `x as bool` (§[10](#sec-casts)), a tile branch and the
`cond` encoding ([polytile.md](polytile.md) §5.8), a tile hole declared
`bool`, the operands of a comprehension predicate's `&&`, `||` and `!`
and the predicate itself (§[16.2](#sec-for-sources)), the catalog's
conversions of a number to `bool` at the host boundary (type_system.md
§3), and `ScopedExpr::is_true`. It is the same on every engine.
Converting to `bool` is reading a truth, which a program writes: it is
never an implicit widening, so a number wired to a `bool` port, or
passed to a `bool` parameter, is refused, and `x as bool`,
`truth(x)` or a comparison is written.

| Value | False when |
|---|---|
| `None` | always |
| `bool` | `false` |
| a number of any width, signed or not | it is zero (`0.0` and `-0.0` among them; `NaN` is true) |
| `str` | it is `""`, `"0"` or `"false"` |
| `bytes` | it is empty |
| a vector of any element type | it is empty |
| `json` | it is `null`, or the boolean, number or string it holds is false by the rows above, or it is an empty array or object |

Every other value is true: a non-empty array, object, byte string or
vector is true whatever it holds, so `[0]` and `{"k": null}` are true.

What a `None` does depends on the reader. `if`, `&&` and `||` are
nodes, and a `None` operand makes their result `None` (none_semantics.md
Rule 1); a tile branch takes its else-arm, and a predicate keeps no
tuple. A comparison is not a truth: `s == "0"` compares, and `s` alone
reads the rule.

`&&`, `||` and `if` read a `bool` operand in native code as written, an
unsigned integer as written by `if` and as `x != 0` by `&&` and `||`,
and a float as `x != 0.0`; an operand of any other type through the
node `truth(x)`, which answers a `bool` by the rule and may be called
directly. Each reading is a `bool` but an unsigned integer `if` reads
as written.

```polydat compile
input cycle: u64
name := "on"
count := mod(cycle, 3)
labelled := if(name, 1, 0)
both := name && count
```

Unary `!` in a statement negates a truth over every operand but an
integer, whose `!` is its bitwise NOT (§[6.3](#sec-unary)): `!s` of a
`str` is true for `""`, `"0"` and `"false"`, and `!x` of a `u64` is
`u64_not(x)`. A predicate's `!` negates a truth (§[16.2](#sec-for-sources)).

---

<a id="sec-calls"></a>
## 8. Function calls

`name(arg, …)`, where each argument is either **positional** (`expr`) or
**named** (`ident: expr`). Positional and named may be mixed (positional
first by convention); the empty call `name()` is allowed. The soft
keyword `input` is accepted as an argument name.

A call's arguments are matched to the callee's parameters by one rule,
for a library node, a module and `if` alike: a named argument fills the
parameter of its name, and each positional argument the first parameter
no argument has filled yet, in order. A call is refused, naming the
callee, when it gives an argument past the parameters (unless the
callee's last parameter repeats, as `sum`'s, `printf`'s and
`assert_one_of`'s do), a name the callee has no parameter of, a
parameter twice, or leaves out a required parameter. A library node's
constants are positional, so an optional parameter it leaves out before
one it gives takes its default, where the parameter has a literal one:
`shuffle(x, size: 1000)` leaves `feedback` at its default and is
`shuffle(x, 0, 1000)`. An optional parameter with no literal default is
left out only with every one after it. A library node's wire may have a
default too, a literal that a call leaving the wire out takes wherever
the wire is: `stability_profile(xs, [10, 20])` leaves `timestamps` at
`[]`. Each refusal is in one form:

```text
to_f64(u, 2)               # `to_f64` takes 1 argument (`input`), and got 2
to_f64(bogus: u)           # `to_f64` has no parameter named `bogus`; its parameters are `input`
unfair_coin(input: c, c)   # `unfair_coin`: the parameter `input` is given twice
```

`unfair_coin(p: 0.9, cycle)` is `unfair_coin(cycle, 0.9)`.

```polydat compile
input cycle: u64
h := hash(cycle)
u := unit_interval(h)
raw := icd_normal(u, 100.0, 15.0)
clamped := clamp_f64(raw, -50.0, 50.0)
```

Named-argument form (common for stdlib module calls):

```polydat
v := dist_normal(mean: 72.0, stddev: 5.0)
code := char_buf(seed: 0, charset: "A-Z0-9", length: 8)
```

An argument that is a bare literal is **promoted** to an anonymous
constant node, which is why calls mix wires and literals freely:
`pow(x, 2.0)` and `exp := 2.0` followed by `pow(x, exp)` compile to the
same graph. The promoted node is compile-constant, so constant folding
removes it at compile time and the literal adds no per-cycle work.
Promotion is one of the closed set of parse-time intrinsics
(§[18](#sec-gaxioms), G6.i) — a library cannot add another.

A promoted literal is of the type of the port it reaches, when it is a
value of that type by the rule of a starting value
(§[2.1](#sec-int-literals), §[12](#sec-externs)): an integer literal of
any integer type whose range holds it and any float type, a float
literal of any float type, `true` and `false` of `bool`, a string
literal of `str`. So `i64_add(a, 2)` adds the `i64` `2`, `min_i64(a, 2)`
and `vec_position_i32(v, 2)` take an `i64`, `pow(x, 2)` the `f64`
`2.0`, and `default_or(a, -1)` over an `i64` `a` the `i64` `-1`. A
literal of that kind outside the type's range is refused, in the words
of the range refusal (`hash(-2)`: ``the literal -2 is no value of its
u64 parameter `input`: value -2 out of u64 range […]``). A literal of
another kind keeps its own type (`2` a `u64`, `-2` an `i64`, `2.5` an
`f64`, `"x"` a `str`), which the assembler converts to the port's type
by the catalog or refuses: `printf("{}", -2)` writes `-2`, and
`hash(2.5)` is refused. A string literal is a `str`, never text a call
parses. A list literal is a constant list (§[2.5](#sec-array-literals)),
of the port's list type where the port has one.

A node's **constant parameter** (`div`'s divisor, `hash_range`'s `max`,
`unfair_coin`'s `p`, any `Const<T>` parameter) is not a wire: the node
reads it as part of what it is. It takes any **effectively-const**
value (§[18](#sec-gaxioms), G5): one fixed for the kernel's life,
computed when the program is built or when the kernel is initialized.

**Known when the program is built:** a literal, a `const` bound to a
literal, or an expression of literals, library calls and such consts.
The expression is replaced by the literal of its value, and is
checked by kind and constraint exactly as the literal written in the
call is ([type_system.md](type_system.md) §2.2.1). The node is built
from it, the build folds what it can, and native code takes it as an
immediate, so these build the same node:

```polydat compile
input cycle: u64
const p := 0.9
const buckets := 5 * 2
a := unfair_coin(cycle, p)
b := unfair_coin(cycle, 0.9)
h := hash_range(cycle, buckets)
```

**Known when the kernel is initialized:** a `const` over an `extern`
(the const captures the extern's value then), an `extern` with no
default read directly, which a binder writes before initialization
(a `for` body's tuple value or cascaded value, a tile projection's
element), or an expression of those, literals, library calls and
consts. A constant parameter is a **state** constant unless its node
says otherwise, and a state constant takes such a value without
changing the program: one program serves every value. When a kernel is
initialized, the value is computed from what it then holds (each const
it reads as the const's own value, once that const is evaluated), the
node's state is derived from it (a polynomial, a lookup table, round
keys, a bound) once per distinct value per program and shared, and the
kernel's own state slots take it; native code reads the value and its
state from those slots where it would bake an immediate. Initialization
compiles nothing:

```polydat compile
input cycle: u64
extern length: u64 = 1000
const n := length
lfsr := shuffle(cycle, size: n)
```

Run with `length=4096`, this answers what `shuffle(cycle, size: 4096)`
does. A value the node refuses fails the kernel's initialization, in the
words the literal's refusal uses (`length` 0 is ``bad constant shuffle:
size must be at least 1: […] (size took 0 when the kernel was
initialized)``, `KernelError::InitConstant`). An optimization that
needs the value when the program is built (a division strength-reduced
by its divisor, a lowering chosen by it) takes the general path for a
value that arrives at initialization.

A **build-only** constant (`#[poly_build("why")]` on the node, or
`ParamSpec::build_only`) is one the program's code is made from, and
takes only a value known when the program is built; a later one is
refused, saying why (``tile_render: program takes a value known when the
program is built (a tile's skeleton, whose projection bodies are
programs compiled with the program), and `k` is fixed only when the
kernel is initialized``). A list parameter, whose elements are the
node's trailing constants, is a state parameter like any other: a list
fixed at initialization takes the place of the one the program was
typed with (the inputs' defaults' list, or the parameter's example),
whatever its length, and initialization refuses one that gives the
node other outputs than the program was built for (`mixed_radix` with
three radixes where the program destructures two digits) or other
native constants.

**Dynamic** (it may change per cycle or at any read): refused when the
program is built, naming what it reads and why that changes: an input,
which changes every cycle; an extern with a default read directly,
which a host may set at any time; a binding that is not a `const`; or
a module, which is not folded; directly or through the consts that
read it (``shuffle: size takes a value fixed for the kernel's life;
`n` reads the input `cycle` through the const `n`, which changes
every cycle``).

A const of zero where the parameter refuses zero is refused as the
literal `0` is (`bad constant hash_range: max must be non-zero`), and a
const of another kind as that literal is (`unfair_coin: p expects f64,
got string "0.9"`). A module passes a constant parameter through: the
caller's literal, the caller's const, or a const of the module's own
body, each reaches the node as its literal, or as a value fixed at
initialization.

<a id="sec-records"></a>
### 8.1 Records: members and destructuring

A call of a node with several outputs answers a **record**
([type_system.md](type_system.md) §8): a fixed, ordered set of named
members, each a wire of its own type. `stability` answers
`{level: f64, stable: bool}`, `date_components` its seven fields, and a
module with several outputs, or one record output, its record.

```polydat compile
input cycle: u64
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
p := stability(xs, 0.1, 2)
level := p.level
ok := stability(xs, 0.1, 2).stable
hour := (date_components(cycle)).hour
(lv, steady) := p
q := if(cycle > 0, p, stability(xs, 0.2, 2))
```

- `name := <record expression>` binds a record: `p` above is the wires
  `p__level` and `p__stable`, and the host reads them as `p.level` and
  `p.stable`.
- `e.member` reads a member of a record expression: a call
  (`stability(xs).stable`), a record binding (`p.level`), a member that
  is a record (`p.a.b`), or a parenthesized expression. Member access
  binds tighter than a unary operator: `-f(x).m` is `-(f(x).m)`. A
  member of a name is a field access (§[11.1](#sec-field-access)), the
  wire `p__level`; a member of any other expression is its own form,
  which projects as written (`(e).m` projects as `e.m`).
- Destructuring binds members by position, of any record expression
  (§[3.1](#sec-destructuring)); a target list longer than the record is
  refused.
- `if(c, a, b)` over two records of one type selects member by member.
- A record of the scope around reaches a `for` body and a tile's
  projection body by the members the body reads, and a scope module
  built under a parent reads a record of the parent in every form the
  parent reads it in, the whole record among them (§[4](#sec-inputs),
  [subcontext_construction.md](subcontext_construction.md) §2.5).

A record is no single value, so it is refused, naming it and its
members, where one is wanted: as an operand, a condition, under `!`, in
a comparison, as an argument to a scalar parameter, and under `as`. An
unknown member is refused naming the members there are, and `.m` on a
value that is not a record naming what it is:

```text
n := stability(xs).nope   # `stability(xs)` has members `level`, `stable`, and no member `nope`
m := cycle.m              # `cycle` is a u64, not a record, so it has no member `m`
s := p + 1                # `p` is a record with members `level`, `stable`, and an operand of `+` is one value; read one of its members, such as `p.level`
```

Two calls of the same pure node with the same arguments in one scope
are one node (type_system.md §8.6), so `f(xs).a + f(xs).b` evaluates
`f` once per cycle; a node with a side channel or nondeterminism, and a
call in a `const`, `shared` or `volatile` binding, is never shared.

<a id="sec-holes"></a>
### 8.2 Holes and function arguments

A module parameter of a function type (§[15.2](#sec-function-types))
takes a **function argument** when the program is built
([module_system.md](module_system.md) §8): a formal module or a library
node by name, or a **partial application**, a call that marks each
parameter it leaves open with the **hole** `_`, by name (`k: 1.5, x:
_`) or by position (`1.5, _`). The holes, not the position, make a call
partial: a call with no hole is an ordinary call everywhere, a value. A
partial application is a function of its holes, in the order they are
written. `fold`'s step and map (§[16.1a](#sec-for-fold)) and a library
node's constant parameter that declares a function type
(`stability_profile`'s `reducer`, module_system.md §8.2) take the same
arguments.

A hole may rename the parameter it leaves open, `lo: _ as extrema`: the
partial function's parameter is then called `extrema` wherever the
function is applied. A hole is never a value, so `as` after `_` is
always an alias, never a cast, and the hole is the whole argument:
nothing computes with it (`_ + 1` is refused).

A hole may stand on a library node's constant parameter,
`hash_range(_, _)`: each call of the function passes that constant, a
value known when the program is built or fixed when the kernel is
initialized (§8), and a value computed per cycle is refused there. A
variadic node is a function too, with holes (`sum(_, _)`) or by name,
when it takes the shape of the type it is passed to; and a function of
no parameters, by name, is what `fn() -> T` takes, called `g()`
([module_system.md](module_system.md) §8):

```polydat compile
input cycle: u64
two(f: fn(f64, f64) -> f64, a: f64, b: f64) -> (y: f64) := {
    y := f(a, b)
}
bounded(f: fn(u64, u64) -> u64, x: u64) -> (y: u64) := {
    y := f(x, 100)
}
make(g: fn() -> f64) -> (y: f64) := {
    y := g()
}
one() -> (o: f64) := {
    o := 1.0
}
s := two(sum, cycle as f64, 0.5)
t := two(max(_, _), cycle as f64, 0.5)
b := bounded(hash_range(_, _), cycle)
m := make(one)
```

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

Inlining `twice` substitutes its argument where the body calls `f`:
`f(x)` is `scale(k: 1.5, x: x)`, the body's arguments filling the holes,
by position in their order and by name by the holes' names, aliases
included (`blend` calls `step(extrema: a, weight: b)`). A function
parameter is passed on by name to another module's function parameter
(`quad`). Nothing is dispatched at run time. These are refused:

```text
a := scale(k: 1.5, x: _)                      # `scale(k: 1.5, x: _)` has a hole `_`, so it is a function, and only a function-typed module parameter takes one; fill every parameter to call it here
a := twice(scale(k: _ as z, x: _ as z), v)    # two holes are named `z`, at …; each open parameter of a partial application has a name of its own
a := twice(scale(k: 1.5, x: _ as f64), v)     # the hole `_ as f64` at … is named `f64`, which is a type; `as` after `_` names the open parameter and never casts, so its name is no type
a := twice(scale(k: 1.5 as extrema, x: _), v) # unknown type `extrema` in `... as extrema` cast; `as` names a type, and renames a parameter only after a hole (`b: _ as extrema`)
a := twice(scale, v)                          # module `twice`: its parameter `f` is fn(f64) -> f64, and `scale` is fn(f64, f64) -> f64; …
```

A body that calls a function parameter with the wrong number of
arguments, or one of a type that does not reach the parameter type's,
is refused naming the parameter's type; so is a body that reads a
function parameter as a value, a function output, and recursion through
function parameters ([module_system.md](module_system.md) §8).

---

<a id="sec-interpolation"></a>
## 9. String interpolation

A string literal containing `{…}` placeholders is **desugared at parse
time** into a `printf` call. The placeholder body is parsed as a full
expression; `{{`/`}}` are literal braces. A malformed placeholder, one
whose body does not parse as an expression (a printf format spec like
`{:05}`, a PromQL label matcher like `{phase="healthy"}`), is text,
braces included, and reads nothing, so it adds no input (§4):

- beside a placeholder that parses, it is text in the interpolated
  string: `"{:05} {x}"` is `{:05} ` followed by `x`;
- in a literal none of whose placeholders parses, the literal silently
  stays a plain `StringLit`, exactly as written, `{{` included, so a
  printf format written by hand (`printf("{:05} {{x}}", v)`) reaches
  `printf` unchanged;
- a literal with no placeholder at all is its text with each `{{` and
  `}}` read as one brace: `"a{{b}}c"` is `a{b}c`.

A string literal that survives the parse is a constant: the compiler
reads no name in it.

```polydat compile
input cycle: u64
(tenant, device, reading) := mixed_radix(cycle, 100, 1000, 0)
tenant_code := mod(hash(tenant), 10000)
device_seq := mod(hash(interleave(tenant, device)), 100000)
device_id := "{tenant_code}-{device_seq}"
label := "sensor_reading"
query := "sum(increase(attempt_failure{phase=\"healthy\"}[1s]))"
braces := "a{{b}}c"
```

`query` is its text and `braces` is `a{b}c`; neither reads a name, so
the program's one input is `cycle`. Printing a plain literal back
doubles its braces where the parser would read a placeholder or an
escape in them, so `a{b}c` prints as `"a{{b}}c"` and reads back the
same.

> **Projection note (important).** `device_id := "{tenant_code}-{device_seq}"`
> parses to a `printf` call, so it **projects back as**
> `device_id := printf("{}-{}", tenant_code, device_seq)`. The
> placeholder-free `label` stays `"sensor_reading"`. The projection is
> the desugared form, and the round-trip is idempotent from there.

---

<a id="sec-casts"></a>
## 10. `as` casts

`<expr> as <type>` declares the type a wire should have and inserts the
adapter that gets it there. The rule, in order:

- same type → a no-op passthrough;
- `x as bool` → the value's truth by the one rule (§[7.2](#sec-truth)),
  for a value of any type: `0`, `0.0`, `-0.0`, `""`, `"0"`, `"false"`,
  an empty list, byte string, JSON array or object, and JSON `null` are
  `false`, and `NaN` is `true`. It is the one conversion to `bool`; no
  other reads a truth;
- `str as T` → the catalog's parse of text into `T`, for every `T` it
  parses (`"5" as u8`, `"-5" as i64`, `"2.5" as f64`, `"[1]" as json`,
  `"ff" as bytes`, `"[1,2]" as vec_i32`): a declared reading of text,
  not a narrowing, which an extern's or a shared cell's text default
  takes too, and which fails on text that is not a `T`;
- `f64 as u64` → a **hard compile error**. Narrowing a float to an
  integer under `as` is disallowed because the rounding is a semantic
  choice the author must make by name: `trunc_u64` (truncate),
  `round_u64`, `floor_u64`, or `ceil_u64`;
- any other pair → exactly the adapter the assembler would insert
  between a wire of the expression's type and a port of the target type,
  from the whole adapter catalog ([Type System](type_system.md) §3):
  every widening (`u64 as f64` is `to_f64`), every register
  retag, and the JSON, text and byte-string conversions the catalog
  defines, a float's JSON (`f as json`) among them. A pair the catalog
  has no adapter for is a compile error naming both types. The catalog
  `as` reads is `assembly::cast_adapter` ([Type System](type_system.md) §3).

Casts may chain (`x as u64 as f64`). A hole's declared type in a tile
(`${x: u64}`, §[17](#sec-tiles)) converts through the adapters the
assembler inserts on its own, which leaves out the parsing ones a cast
has: a `str` wire under `${x: u64}` is refused, and the hole writes the
conversion in its expression ([polytile.md](polytile.md) §3).

```polydat compile
input cycle: u64
x := hash(cycle)
ratio := (x as f64) / 4294967296.0
```

`ratio` projects as `((x as f64) / 4294967296.0)`. The cast binds tighter
than `/`, so the projection's parenthesization matches the source's.

```text
narrowed := some_f64 as u64    # REJECTED: use round_u64 / trunc_u64 / …
```

---

<a id="sec-fields-cursors"></a>
## 11. Field access and cursors  **[↔ programmatic]**

<a id="sec-field-access"></a>
### 11.1 Field access

`base.field` reads the wire its levels flatten to: a cursor's
projection, or a member of a record binding (§[8.1](#sec-records)). The
base is a bare identifier (or soft keyword); a member of a call or a
parenthesized expression is member access (§[8.1](#sec-records)), and a
parenthesized name is the name (`(p).a` is `p.a`). **Chained** dots are
accepted and flattened with `__`: `q.cursor.idx` becomes
`FieldAccess { source: "q__cursor", field: "idx" }`, reading wire
`q__cursor__idx`.

A projection of a cursor the scope does not declare is the projection of
an enclosing scope's cursor: a `for` body (§[16](#sec-for)) and a scope
module built under a parent (§[4](#sec-inputs)) each read `q.ordinal` of
a cursor `q` around them as they read a plain name of that scope, through
an extern of the projection's wire (`q__ordinal`), at any depth where each
scope between carries it. A scope carries every projection of a cursor it
declares, read or not, and a projection of an enclosing cursor that its
own body reads. A projection of a name that is a cursor in no scope
around the body, and one the cursor lacks, are refused, naming the scope
the cursor was found in:

```text
`r.ordinal` at line 1, col 6: `r` is neither a record nor a cursor in this scope, so it has no `ordinal`, and no scope around it declares a cursor `r`
`q.bogus` at line 1, col 6: cursor `q` of the scope this module is built under has no projection `bogus`; its projections are `ordinal`, `partitions`; a cursor declared `over` a partition also has `cursor`
```

<a id="sec-cursors"></a>
### 11.2 Cursors

A **cursor** is a named `u64` ordinal: a position into a dataset,
used to read its records. Its declaration uses `=` (not `:=`):
`cursor <name> = <constructor> [over <expr>]`. A cursor has no fields or
schema of its own; data is read through accessor functions that take
the cursor's ordinal and return the record's values. The optional `over <expr>` clause
([Cursor Partitions](cursor_partitions.md)) supplies a partition source.

```polydat
cursor users = range(0, 1000000)
```

```polydat
cursor q = range(0, 100) over p
i := q.cursor.idx
ratio := (i as f64) / 100.0
```

> The `over` clause is part of the canonical projection — `pp_cursor`
> emits it, so a cursor with `over` round-trips faithfully. The paired
> AST builder is in the
> [programmatic guide](polydat_grammar_programmatic.md#p-cursor-over).

The **constructor** is an ordinary expression. `range(start, end)` is the
finite-ordinal form. The cursor-sugar forms of §[11.3](#sec-cursor-sugar)
rewrite to a `range(…)` constructor at compile time.

<a id="sec-cursor-sugar"></a>
### 11.3 Cursor sugar

A **cursor sugar** form is a cursor constructor that the compiler
rewrites into a `range(…)` constructor plus bindings placed after the
cursor. A node module registers each form (`dsl::cursor_sugar`), and
the registry is open to any node module. The vectordata module
registers three forms. They parse in every build and compile under the
`vectordata` feature, so the blocks in this section are round-tripped
and not compiled.

Each form reads one facet of a dataset profile, the base vectors or the
query vectors. Its arguments are string literals, and the compiler joins
the dataset and the profile into one source name, `"<dataset>:<profile>"`.

| Sugar | Means |
|---|---|
| `vectordata_base(dataset, profile)` | `vectordata_source(dataset, profile, "base")` |
| `vectordata_query(dataset, profile)` | `vectordata_source(dataset, profile, "query")` |
| `vectordata_source(dataset, profile, facet)` | The long form below for `facet`, which is `"base"` or `"query"`. |

The base facet, as sugar:

```polydat
cursor row = vectordata_base("example", "label_00")
```

The long form it means:

```polydat
cursor row = range(0, vector_count("example:label_00"))
__row_prebuffer := dataset_prebuffer("example:label_00")
row__vector := vector_at("example:label_00", row.ordinal)
```

The query facet, as sugar:

```polydat
cursor q = vectordata_query("example", "label_00")
```

The long form it means:

```polydat
cursor q = range(0, query_count("example:label_00"))
__q_prebuffer := dataset_prebuffer("example:label_00")
q__vector := query_vector_at("example:label_00", q.ordinal)
```

The cursor ranges over every vector of the facet. `__<cursor>_prebuffer`
loads the profile once, when the kernel is initialized, so reads at
cycle time hit memory that is already loaded. `<cursor>__vector` is the
vector at the cursor's ordinal. The sugar also declares that binding as
the cursor's `vector` projection, so `row.vector` reads it and a host
lists it among the cursor's projections. The long form binds the same
wire, which `row.vector` reads (§[11.1](#sec-field-access)), but it
declares no projection. A facet's other columns, such as metadata or
ground truth, have no sugar and are read with their accessor functions.

---

<a id="sec-externs"></a>
## 12. Externs  **[↔ programmatic]**

`extern name: type [= default]` declares a typed input that the host
writes by name. Its value is fixed when the scope is initialised (via
Context Fusion) rather than advancing per cycle like an `input`. The
default is optional.

```polydat compile
input cycle: u64
extern scale: u64
result := cycle * scale
```

`result` projects as `(cycle * scale)`. Externs are the typed,
host-written counterpart to coordinate inputs; the paired builder is in
the [programmatic guide](polydat_grammar_programmatic.md#p-extern).

```polydat
extern balance: f64 = 0.0
extern session_id: u64 = 0
```

A default is a literal, and is a value of the declared type, held in
the type's carrier ([Type System](type_system.md) §1, §2.1):

- an integer literal, possibly negated, for every integer type, `u8` to
  `u64`, `i8` to `i64`, `u128` and `i128`, and for every float type;
- a float literal, possibly negated, for `f16`, `f32` and `f64`, an
  `f32` or `f16` default being the `f64` converted as
  `convert::to_port` converts one;
- a string literal for `str`, and, converted by the catalog's adapter
  from `str` (`convert::to_port`), for every other type: `"5"` for a
  `u64` is `5`;
- `true` or `false` for `bool`, and no number (§[2.6](#sec-bool));
- a list literal for a list type, each element a value of its element
  type (§[2.5](#sec-array-literals)): `extern v: vec_i32 = [1, 2]`;
- for a `dyn` extern, the literal in its own type: a non-negative
  integer as a `u64`, a float as an `f64`, a string, a boolean.

This is the one rule of a starting value written as a literal: a
typed `shared` initializer (§5.2) follows it too. A float literal is no
default of an integer type, and text that spells no value of the type
is refused at compile in the adapter's words. A number outside the
declared type's range is refused at the build the same way whatever
form it is written in, an integer, a float or text, and whatever the
type: `AssemblyError::InputDefault` holding `WriteError::OutOfRange`,
naming the slot, the type and the number as written, in the words a
host's write of an out-of-range value gets
([Type System](type_system.md) §4, "One refusal for a number out of
range").

```polydat compile
input cycle: u64
extern level: u8 = 255
extern offset: i64 = -1
extern ratio: f32 = 1.5
extern weight: f64 = 2
extern low: i8 = -128
```

```text
extern level: u8 = 256      # REJECTED at the build: value 256 exceeds u8::MAX (255)
extern low: i8 = -129       # REJECTED at the build: value -129 out of i8 range [-128, 127]
extern level: u8 = -1       # REJECTED at the build: value -1 out of u8 range [0, 255]
extern level: u8 = "256"    # REJECTED at the build: value 256 exceeds u8::MAX (255)
extern ratio: f32 = 1e300   # REJECTED at the build: value 1e300 out of f32 range [...]
extern count: u64 = 1.5     # REJECTED: a float literal is not a value of type u64
extern flag: bool = 1       # REJECTED: an integer literal is not a value of type bool
```

A host's `name=value` assignment (the `polydat` binary's bare
`name=value` argument or `--set`, `transform::assign_values`) makes the
text the extern's default, as a string literal, and a string literal
default of a type other than `str` and `dyn` is converted to the
declared type by the catalog's adapter from `str`
(`convert::to_port`): `d=255` for `extern d: u8` is the `u8` 255, and
`d=256` is refused at the build as the literal `256` is ("an input's
default: out of range writing to slot 'd', declared u8: value 256
exceeds u8::MAX (255)"). Text the type does not take at all is refused
at compile with the adapter's words (`d=soon`: "cannot convert str to
u8: … invalid digit found in string").

<a id="sec-streams"></a>
### 12.1 Streams: `extern x: stream(T, keep: N)`

An extern of a **stream type** is an input the host appends to
([carried_folds.md](carried_folds.md) §2, §3.1): `Kernel::append`
adds the elements that arrived since the last append, as one write, and
`reset_inputs` empties it. `stream(T, keep: N)` is the one type form
that writes it, opened by `stream` where a type is written and `(`
follows, as `fn(…)` opens a function type, so `stream` is a name like
any other elsewhere. `T` is `u64`, `i64`, `f64`, `bool` or `str`, or a
record type of those; `keep:`, an integer literal from 1 to 2^24,
defaults to 1. A stream takes no default.

```polydat compile
input cycle: u64
type Sample := {ts: i64, rate: f64}
extern rates: stream(f64, keep: 150)
extern samples: stream(Sample, keep: 600)
newest := vec_last(rates)
seen := stream_count(rates)
total := fold(for x in rates, f64_add(_, _), 0.0)
times := samples.ts
```

Read as a value, a stream is the list it keeps, its newest `keep`
elements oldest first (`rates`, `samples.ts`); in a `fold`'s source it
is its whole history, and the fold carries its accumulator across
appends. `stream_count(x)` and `stream_ended(x)` read its count and its
ended flag. The folds over a stream, their `split:`, `keep:`, `last:` and
`unstep:`, and their product streams are
[comprehension_forms.md](comprehension_forms.md) §9.5.5, "Carried
folds"; the examples are `examples/streams_*.polydat`.

A **`shared` stream**, `shared x: stream(T, keep: N) := []`, is a stream
that is a register of the scope that declares it, as a `shared` binding
is one ([carried_folds.md](carried_folds.md) §3.11, [scope_model.md](scope_model.md)
§6.3). `[]`, the empty history, is its only start. Every fork of the
scope and every kernel built under it reads its one state, and appends
to it through an outbox of its own, which a commit or the kernel's drop
publishes; the declaring kernel appends to it directly and ends it.
`stream_dropped(x)` counts the contributions a writer's drop published
after its end, which were discarded. A fold over it reads `shared`
streams alone. With `distributed: true` every kernel under the scope
folds its own elements and sends the accumulators, which the scope
combines; its folds are in the monoid form, a lift (`map:`), a combine
(the step) and an identity (`init`) ([carried_folds.md](carried_folds.md)
§3.12).

A kernel built under the scope that binds the stream's name to a
segmented fold of a stream of its own (`latencies := fold(for x in
local, …, split: …)`) feeds the scope's stream: each product its
segments close is one element it contributes, through its outbox, and
the end of its scope (its drop, `release_child`) contributes its open
segment, if it holds an element. This is the form a child writes a
scope's `shared` name with, a binding of the name; for a stream its
value is a segmented fold whose products are of the stream's element
type, which the build and the binding check, and the stream is not
distributed ([carried_folds.md](carried_folds.md) §3.11.6).

```polydat compile
input cycle: u64
shared latencies: stream(u64, keep: 16) := []
observed := fold(for l in latencies, u64_add(_, _), 0)
samples := stream_count(latencies)
late := stream_dropped(latencies)
```

A module's output may be of a stream type, `-> (w: stream(T))`, written
with no `keep:` (carried_folds.md §3.4.1, "Passing a rule once"). It is
the module's one output, and the body binds it to a `fold` with
`split:` whose products are of type `T`: the call's one target is then
that product stream, kept as the fold's `keep:` says, read, closed and
counted by the target's name. The standard library's `*_segments`
modules are of this form:

```polydat compile
input cycle: u64
extern xs: stream(f64, keep: 16)
phases := welford_segments(for x in xs, map: x, split: x < 0.5, keep: 8)
means := phases.mean
closed := stream_count(phases)
```

The split, passed to the module's `fn(...) -> bool` parameter, is a
`bool` constant, a function by name or a partial application whose open
parameters are the split's names, or the short form, an expression over
them, read at the fold that uses it.

---

<a id="sec-modules"></a>
## 13. Module definitions  **[↔ programmatic]**

A module is a named, typed, reusable computation unit:
`name(params) -> (outputs) := { body }`. Parameters are input slots,
outputs are output ports, the body is a statement block. Modules infer
inputs from unbound references and outputs from terminal bindings; the
explicit signature pins the contract.

```polydat compile
sine_wave(input: u64, period: u64) -> (value: f64) := {
    pos := to_f64(input % period)
    per := to_f64(period)
    value := sin((pos / per) * 6.283185307179586)
}
```

The body uses `input` (a soft keyword) as a parameter name and type-aware
infix that resolves to `f64` once operands are `f64`. The paired builder
is in the [programmatic guide](polydat_grammar_programmatic.md#p-module).

A parameter's declared type is a typed slot: the caller's argument
reaches the body as a value of it. A wire argument reaches it by the
language's one widening relation (type_system.md §3, "The widening
relation"), a `u8` for a `u64`, a `u64` for an `f64`, or is refused,
naming the module, the parameter and both types (`mt(x: u8)` called with
`cycle` is refused: a `u64` does not widen to `u8`); a literal argument
is a value of the declared type by the rule of a call's literal
(§[8](#sec-calls)), so `mu8(5)` passes the `u8` `5` and `mi(2)` the
`i64` `2`, and one outside the type's range, or of another kind, is
refused. In the body the parameter is of its declared type:
`type_of(x)` is `"u8"`. A `dyn` parameter takes any argument as it is.
The arguments are matched to the parameters by the rule of every call
(§[8](#sec-calls)).

An output's declared type is the module's contract: the body's answer
reaches the caller as that type, by the same widening relation (a
comparison's `bool` for `-> (c: u64)`, a `u8` for `u64`, a `u64` for
`f64`), and is refused when the program is built otherwise (an `f64` for
`u64`, a `str` for `u64`, a `u64` for `bool`), naming the module, its
line, the output and both types ([module_system.md](module_system.md)
§4).

A parameter, never an output, may have a function type
(§[15.2](#sec-function-types)), and takes a function when the program
is built (§[8.2](#sec-holes)); and a parameter, never an output, may
have the comprehension type `for` (§[15.2](#sec-function-types)), and
takes a comprehension when the program is built.

A module may have no parameters, `welford_init() -> (w: Welford) := {
… }`, and is called with none, `welford_init()`.

A parameter or an output may have a record type (§[15.1](#sec-record-types)),
written out or by its alias. A record argument must be a record of the
parameter's type; the body reads its members (`w.n`). A record output
is the body's record binding of its name:

```polydat compile
type Welford := {n: u64, mean: f64, m2: f64}
start(seed: f64) -> (w: Welford) := {
    w := triple(0, seed, seed)
}
triple(n: u64, mean: f64, m2: f64) -> (n: u64, mean: f64, m2: f64) := {
    n := n
    mean := mean
    m2 := m2
}
step(w: Welford, x: f64) -> (w: Welford) := {
    n := w.n + 1
    d := x - w.mean
    mean := w.mean + d / (n as f64)
    w := triple(n, mean, w.m2 + d * (x - mean))
}
empty() -> (w: Welford) := {
    w := triple(0, 0.0, 0.0)
}
s := step(start(0.0), 2.0)
avg := s.mean
first := step(empty(), 4.0).mean
```

> **Projection note.** Module bodies project with four-space-indented
> statements inside `{ … }`, and inner binops are parenthesized while
> calls are not — so the body projects as
> `pos := to_f64((input % period))` / `per := to_f64(period)` /
> `value := sin(((pos / per) * 6.283185307179586))`. Idempotent from there.

---

<a id="sec-pragmas"></a>
## 14. Pragmas

`pragma <name>` is a statement that opts a scope into a compile-time
check. It takes a bare name and no arguments. The recognized pragmas
are these:

- `strict_values` turns on the strict-wire checks
  ([graph_compiler.md §2.3](graph_compiler.md#sec-strict-wires)). A
  constant fed to a port that declares a value constraint is checked at
  build, and any other source feeding such a port gets a runtime guard.
- `strict_types` is accepted and acknowledged, and it has no effect.
  Wires are statically typed, so a runtime type assertion would have
  nothing to catch.
- `strict` is a pragma of its own. It implies `strict_values` and
  `strict_types`. Names are checked without it: a comprehension that
  reads a name nothing binds is refused under every pragma and under
  none (`ValidationError::V3UnresolvedNames`, comprehension_forms.md §5
  V3).

**Unknown pragmas are forward-compatible.** An unknown name is logged
as a warning (`UnknownPragma`), never an error.

```polydat
pragma strict_types
```

**The host's strict switch is `pragma strict` at the top scope.** A
host that compiles with `CompileOptions::strict`, or the binary's
`--strict`, compiles the program as if `pragma strict` were written at
its top: strict value checks and strict type checks hold in the
program and in every scope that inherits its pragmas (§[14.1](#sec-pragma-scoping)). A module body follows its own
pragmas alone under a strict host as under any other. The switch also
turns on the checks that have no pragma, such as the refusal of an
implicit type coercion, a binding nothing reads, and a positional module
argument; those are listed on `CompileOptions`.

<a id="sec-pragma-scoping"></a>
### 14.1 Pragma scoping

Pragma scoping is **lexical**. A pragma applies to the scope it is
written in and to every scope nested in it. The scopes are a program, a
`for` body, and a module body. A pragma applies to its whole scope,
wherever in the scope it is written. A `for` body is a nested scope: it
compiles under the enclosing scope's pragmas plus its own. Pragmas are
presence-only, so a nested scope can add to the set and never conflicts
with it. A pragma never reaches an enclosing scope.

A module body is a scope of its own and is not nested in the program
that calls the module. It compiles under the pragmas it declares and no
others, whether the module is defined in the calling program or in a
library file, so a module compiles the same way under every host.

A tile (§[17](#sec-tiles)) is not a scope. It declares no pragmas, and
its holes and its projection bodies compile under the pragmas of the
scope the tile is written in: a tile in a program under the program's, a
tile in a `for` body under the body's, and a tile in a module body under
the module's own ([Polytile](polytile.md) §6). A projection body is
compiled as a `for` body is, with that scope's set.

A pragma in a `for` body applies to the body. The program around it is
unchecked:

```polydat compile
input cycle: u64
d := mod(hash(cycle), 100)
b := mod_wire(cycle, d)
for k in 1..3 {
    pragma strict_values
    c := mod_wire(cycle, k)
}
```

Here `c`'s divisor gets a runtime guard and `b`'s does not.

A module's pragma applies to the module's own bindings. It does not reach
the host that calls the module:

```polydat compile
checked(a: u64, n: u64) -> (out: u64) := {
    pragma strict_values
    out := mod_wire(a, n)
}
input cycle: u64
s := checked(cycle, 7)
b := mod_wire(cycle, s)
```

The module's `mod_wire` is checked: its divisor is the constant 7, which
is checked at build. The host's `mod_wire` is not checked. In the other
direction, a `pragma strict_values` in the host checks the host's
bindings and none of the bindings of a module that declares no pragma.

An enclosing scope's pragma applies to every nested scope, so this
program fails at build on the constant zero divisor in its body:

```text
pragma strict_values
input cycle: u64
for k in 1..3 {
    c := mod_wire(k, 0)
}
```

The type round-trip lint ([graph_compiler.md §2.3](graph_compiler.md#sec-strict-wires))
follows the same rule. Each binding is linted under the pragmas of the
scope it is written in, so a round trip is an error when that scope has
`strict_values` on and a warning otherwise. A round trip inside a
module that declares `strict_values` fails the build under a host that
declares no pragma, and the host's own round trips stay warnings. A
round trip inside a module that declares no pragma is a warning under a
strict host, whose own round trips fail the build.

Name checking (comprehension_forms.md §5 V3) depends on no pragma. A
comprehension's names are checked against the scope its statement is
written in: a `for` statement's, a producer binding's, a `fold`'s
source's and a tile's `@for`'s in the scope that holds the statement,
and a producer binding's in a module body against the module's inputs
and bindings. A name nothing binds fails the build, under `strict` and
without it, because reading it as None would give the program an answer
its author did not write. This program fails at build, naming `limt`
and suggesting the `limit` the scope has:

```text
input cycle: u64
limit := 2
for k in 1..4 where {k} > {limt} {
    x := hash(k)
}
```

```text
`for k in 1..4 where {k} > {limt}` at line 3, col 1: V3: `limt` read by predicate `{k} > {limt}` is bound neither by the comprehension nor by the scope it is evaluated in; did you mean `{limit}`?
```

A name that is bound but holds None at run time, such as an extern with
no default, is not refused, and reads None:

```polydat compile
input cycle: u64
extern limit: u64
for k in 1..4 where {k} > {limit} {
    x := hash(k)
}
```

---

<a id="sec-types"></a>
## 15. Types nameable in syntax

The complete set of type keywords usable in `input x: T`, `extern x: T`,
`<expr> as T`, and module signatures is fixed by `PortType::from_keyword`
(`polydat-grammar/src/port_type.rs`, re-exported as `polydat::ast::PortType`):

```text
u64 f64  u32 i32  i64 f32  u8 i8  u16 i16  f16  u128 i128
reg128  reg_i8x16 reg_i16x8 reg_i32x4 reg_i64x2 reg_f16x8 reg_f32x4 reg_f64x2
bool
str
bytes
json
ext
handle
vec_f32 vec_i32 vec_f64 vec_i64 vec_f16 vec_i16 vec_i8
vec_u64 vec_bool
vec_str
forms fragment admitted_rows
```

The last three are the **dataset types**: what a vector dataset
publishes about its predicates and records, carried as the types
`vectordata` defines ([type_system.md](type_system.md) §1.8). A `forms`
wire is a constant holding the forms of a facet's records, a `fragment`
wire names one record among them for a cycle, and an `admitted_rows`
wire is the set of base positions a query's predicate admits. Only the
dataset nodes of the `vectordata` feature make their values, and a
program names the types where it passes one between scopes
(`extern outer: forms`).

> **Spelling gotchas.** Vector keywords are **underscored**: `vec_f32`,
> not `vecf32`. Register-lane keywords are `reg_i8x16` … `reg_f64x2` plus
> raw `reg128`. There is **no `f128`** (stable Rust has no such type) and
> **no `none`** keyword (`None` is a runtime `Value` sentinel, not a
> type). An unknown keyword is a loud diagnostic, never a silent default:
> the parser refuses it where it is written in an `input` or `extern`
> (`` `strr` is not a type keyword ``), and the compiler where a record
> type may be written (§[15.1](#sec-record-types)).
> Each type has exactly one keyword, the one `Display` and
> `PortType::to_keyword` print. The capitalised spellings polydat
> accepted before 0.10.0 (`String` and `Str`, `Json`, `Ext`) are refused
> wherever a type is named, with the keyword to write instead:
> `` `String` is no longer a type keyword; write `str` ``
> (`PortType::retired_keyword`).

```polydat
input cycle: u64
extern threshold: f64 = 0.5
extern tag: str
extern embedding: vec_f32
```

<a id="sec-record-types"></a>
### 15.1 Record types and `type`

Where a module parameter or output, or a `shared` annotation, is
written, a type may also be a **record type**, `{name: type, …}`, or
the name of one declared with `type`
([type_system.md](type_system.md) §8.2):

```polydat compile
input cycle: u64
type Welford := {n: u64, mean: f64, m2: f64}
type Summary := {stats: Welford, label: str}
```

A record type has at least one member and no two of one name, and a
member may be a record. Record types are structural, so an alias names
a type and does not make one: `{n: u64, mean: f64, m2: f64}` written out
is `Welford`. A name is declared once in a scope (a second declaration
is refused, naming both lines), and an alias that names itself through
its members is refused. A name that is neither a keyword nor an alias
the scope sees, its own or one a library file exports, is refused where
the module is defined or the binding compiled (`` `strr` is not a type:
neither a type keyword nor a `type` declared in this scope or exported
by a library module ``). `extern` and `input` take type keywords only.

```text
type T := {a: u64}                         # `type T` at line 3, col 1: `T` is declared at line 2 as well; a type is declared once in a scope
type T := {b: u64}
type L := {next: L}                        # module 'u' (line 3): `{next: L}`: the type names itself through its members, so it has no end
u(a: L) -> (o: u64) := { o := 1 }
u(a: u64) -> (o: Nope) := { o := a }       # module 'u' (line 2): `Nope` is not a type: neither a type keyword nor a `type` declared in this scope or exported by a library module
```

<a id="sec-function-types"></a>
### 15.2 Function types

Where a module parameter's type is written, a type may also be a
**function type**, `fn(T, …) -> T`, or the name of one declared with
`type` ([type_system.md](type_system.md) §9):

```polydat compile
input cycle: u64
type Step := fn(f64, f64) -> f64
type Reach := fn(u64) -> {jump: f64, ascent: bool}
```

A function type has any number of parameters, each a type of one value
or a record, and one result, a record for several values; `fn() -> T`,
of none, takes a function of no parameters by name. `fn(...) -> T`
is the **variadic** function type: it takes a function of any
parameters that answers a `T`, which the body calls with the arguments
the function's holes take, or passes on, as the standard library's
reducers pass their `map` to `fold`
([module_system.md](module_system.md) §8.1).

`for` is the **comprehension type**: a parameter of it takes, when the
program is built, a `for` expression or the name of a producer, which
the body uses where it uses the parameter, as `fold`'s source or a
further module's `for` argument. It is no value: it is refused as an
output, a record's member and a function type's parameter or result,
and an argument that is no comprehension is refused. Function types
are structural, as record types are. A function type anywhere but a
module parameter is refused: as an output (a function is never
returned), a record's member or a `shared` annotation (a function is
never stored), and a function type's parameter or result.

A program with each form: a record alias, modules whose parameters and
outputs are of it, a function parameter of a function type over it, a
partial application, a member of a binding and of a call,
destructuring of a record binding, and a `fold` whose map renames its
hole. It is built from the AST types in
[the programmatic guide](polydat_grammar_programmatic.md#p-records-functions):

```polydat compile
input cycle: u64
type Point := {x: f64, y: f64}
point(x: f64, y: f64) -> (x: f64, y: f64) := {
    x := x
    y := y
}
scale(k: f64, p: Point) -> (q: Point) := {
    q := point((k * p.x), (k * p.y))
}
twice(f: fn(Point) -> Point, p: Point) -> (q: Point) := {
    q := f(f(p))
}
v := to_f64(cycle)
b := twice(scale(k: 2.0, p: _), point(v, 1.0))
bx := b.x
y := point(v, 2.0).y
(px, py) := b
s := fold(for i in 0..4, f64_add(_, _), 0.0, map: to_f64(_ as i))
```

A function type and the type `for` anywhere but a module parameter are
refused, where the module or the record is used:

```text
f(x: f64) -> (g: fn(f64) -> f64) := { … }   # module 'f' (line 2): output `g` is the function type `fn(f64) -> f64`; a module answers values, and a function is never returned (module_system.md §8)
type T := {g: fn(f64) -> f64}               # module 'm' (line 3): `{g: fn(f64) -> f64}`: its member `g` is the function type `fn(f64) -> f64`; a record's members are values, and a function is never stored (type_system.md §9)
f(x: f64) -> (g: for) := { … }              # module 'f' (line 2): output `g` is the comprehension type `for`; a module answers values, and a comprehension is never returned (module_system.md §8)
```

---

<a id="sec-for"></a>
<a id="sec-comprehension"></a>
## 16. The `for` construct

`for` is one keyword with two readings that share one compiled form
([The `for` Construct](for_traversal.md)). As an **expression**,
`name := for <comprehension>` binds the comprehension as a value: a
**producer** wire of type `Streamer`. As a **statement**,
`for <source> { body }` with no l-value is a **traversal**: one child
scope activates per tuple, and the comprehension's element names are
wires inside the body. The comprehension algebra itself (constructors,
validity axioms, optimizer rewrites, IR) is specified in
[`comprehension_forms.md`](comprehension_forms.md); this section
specifies the statement-language surface.

```text
statement          ::= ... | for_stmt
binding            ::= modifier* ident ":=" expr        (* expr may be for_expr *)
expr               ::= ... | for_expr

for_expr           ::= "for" comprehension_text
                    |  "for" ident ("where" predicate)? ("order" strategy ("/" int)?)?   (* derivation *)
for_stmt           ::= "for" for_source "{" statement* "}"
for_source         ::= comprehension_text                (* inline comprehension *)
                    |  ident                             (* a bound producer *)

comprehension_text ::= clause ("," clause)* ("where" predicate)? ("order" strategy ("/" int)?)?
                    |  "[" ("for" comprehension_text ","?)+ "]" ("where" predicate)? ("order" strategy ("/" int)?)?   (* union *)
clause             ::= ident "in" source
                    |  "(" ident ("," ident)+ ")" "in" source
```

<a id="sec-for-capture"></a>
### 16.1 The captured text

The lexer captures everything after `for` as **one token**: up to the end
of the line at bracket depth zero or a `{` at bracket depth zero, whichever
comes first (a bracketed union runs across lines, one member per line), with
string literals skipped whole. The captured text is handed to the
comprehension parser unchanged, so the comprehension grammar is defined
only by that parser and `pp_file` prints the text back as written. A
string literal in the header closes on the line it opens on: one that
does not is refused where it opens, since inside an open bracket the
capture would otherwise run on through the comments and statements of
the lines after it:

```text
for k in ["a, "b"] {    # unterminated string at line 1, col 17: a string in a `for` header closes on the line it opens on (polydat_grammar.md §16.1)
```

Three rules follow:

- A traversal's `{` must open **on the same line** as its comprehension;
  `for k in 1..4` followed by a newline is a parse error naming the
  missing block.
- A `{name}` reference inside a `where` predicate is part of the text
  (a block brace is never immediately followed by an identifier and a
  closing brace), so `for k in 1..9 where {k} > 3 {` reads as intended.
- A trailing `//` or `#` comment on the line is not captured.

A comprehension written as a call's argument, as a list literal's
element, or as a parameter's type, is one item of a list: there the
capture also ends at a comma at depth zero that begins no further clause
(`, j in 0..3` and `, (a, b) in (xs, ys)` go on, `, step` ends it), and
the comma is the list's. A list source in such a
comprehension is written in brackets, `k in [1, 2, 3]`.

<a id="sec-for-fold"></a>
### 16.1a Folding

`fold(source, step, init)` and `fold(source, step, init, map: f)` fold a
comprehension's tuples into one value
([comprehension_forms.md](comprehension_forms.md) §9.5.5): per tuple, in
the comprehension's order, `acc := step(acc, tuple…)`, or `acc :=
step(acc, f(tuple…))`, starting at `init`; the result is the last
accumulator, and `init` for an empty source. The source is a `for`
expression or a producer's name; the step and the map are function
arguments (§[8.2](#sec-holes)); the elements fill their open parameters
by name when every element's name is one's, by position otherwise. The
accumulator is a value or a record.

```polydat compile
input cycle: u64
extern n: u64 = 8
sample(i: u64, c: u64) -> (x: f64) := {
    x := to_f64(i * c)
}
s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: sample(i: _, c: cycle))
m := mean_of(for i in 0..{n}, map: sample(i: _, c: cycle))
w := fold(for i in 0..{n}, welford_step, welford_init(), map: sample(i: _, c: cycle))
spread := w.m2
```

A fold is refused, naming the argument, when its source is no
comprehension, its step or map is no function or takes another number
of values than it is given, and when its start is not of the type its
step answers:

```text
s := fold(3, f64_add(_, _), 0.0)                                # line 2, col 6: `fold`: its source `3` is no comprehension; write a `for` expression (`for i in 0..{n}`) or the name of a producer (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, 1.0, 0.0)                              # line 2, col 6: `fold`: its step `1.0` is a value, not a function; pass a module or a library node by name, or a partial application with a hole `_` for each open parameter (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, f64_add(_, _), 0.0, map: f64_add(_, _)) # line 2, col 6: `fold`: its map `f64_add(_, _)` has 2 open parameters, and the source's tuples have 1 element (`i`); the map takes the tuple's elements, one per open parameter (comprehension_forms.md §9.5.5)
s := fold(for a in 0..2, b in 0..2, u64_add(_, _), 0)          # line 2, col 6: `fold`: its step `u64_add(_, _)` has 2 open parameters, and it takes the accumulator and the tuple's 2 elements (`a`, `b`), one per open parameter in the order the holes are written (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, u64_add(_, _), 1.5)                    # line 2, col 6: `fold`: its starting accumulator `1.5` is a f64, and its step `u64_add(_, _)` answers a u64; the start is a value of the type the step answers (comprehension_forms.md §9.5.5)
```

<a id="sec-for-sources"></a>
### 16.2 Sources, predicates, and order

`source` is the comprehension's source surface: literal lists
(`10,20,30`, `load,verify`, `true,false`), `lo..hi` ranges (`a..=b`
inclusive, `a..b step c`), generator calls such as
`partitions("*/4", n)` and `subdivide(p, n)`, string comprehensions, and
`{name}` references to wires of the enclosing scope, which are resolved
when the traversal is opened. A continuous source is a float range
(`0.0..1.0`, uniform over the interval) or a named measure,
`normal(0, 1)`, drawing from the measure's own support, and
`exponential(1) on 0.0..1.0` for the measure restricted to an interval;
the measures are the closed set `normal`, `exponential`, `pareto`,
`beta`, `log_normal`, `gamma`, and `uniform01`, each taking its own
parameters in order or none for the standard ones. A measure is always
written as a call: `uniform01()` and `normal()` are the standard
measures, and a bare `uniform01` is not read as a measure: before `on`, or
under an order other than `lex`, it is refused with an error that says to
write the call. A measure called with arguments that are not its parameters
is refused with an error naming the measure and its parameters. A continuous source
projects only under a sampling order, per the order rules below.
A depth-0 comma starts a new clause only
when followed by `<ident> in`, so value-list and argument commas stay
inside one clause.

Every split of the comprehension text (at `where` and `order`, at
clause commas, at ` in `, at a list's or a call's commas, at a
measure's ` on `, at a range's `..`) reads a string literal by one
rule, the expression grammar's: a string opens at a `"` or `'`, a `\`
inside it escapes the character after it, and it closes at the next
unescaped quote of its kind. A keyword, a comma or a bracket inside a
string therefore splits nothing: `w in "a where b"` is a string
comprehension of three tokens, `w in "x", "a order lex/1"` a list of
two strings, and `where {w} != "x\" where \"y"` one comparison with the
string `x" where "y`. A string's value reads the expression grammar's
escapes (`\n`, `\t`, `\\`, and the delimiting quote), in a source and
in a predicate alike. Outside a string, a bracket pairs only with one
of its own kind (`(` with `)`, `[` with `]`, `{` with `}`), and a text
holding a bracket that pairs with none, a closer of another kind, a
closer with nothing open, or an opener never closed, is refused, the
error naming the bracket and its offset. Text of any characters is
read at character boundaries, so a multi-byte character anywhere in it is a character
like any other. An unbracketed list may hold quoted strings,
`"x", "y"`, the same list as `["x", "y"]`. A measure's parameters each
have a domain (a mean is any finite number; a stddev, rate, scale,
shape, alpha and beta are greater than 0), and one outside it is a
parse error naming the measure, the parameter, the domain and the
value (comprehension_forms.md §3.1). Tuple clauses `(a, b) in (…)` zip in parallel;
`zip_truncate(…)` and `zip_cycle(…)` choose the zip mode.

`where <predicate>` keeps the tuples for which the predicate is true.
A predicate is a boolean expression over the tuple's elements, each
written `{name}`; a `{name}` the tuple does not bind resolves in the
scope the traversal opens in. It groups by the language's one
precedence table (§[6.1](#sec-precedence)):

| Binds | Operators in a predicate |
|---|---|
| tightest | unary `!` and `-` |
| | arithmetic (`**`, then `* / %`, then `+ -`), then the bitwise operators, in §6.1's order |
| | comparisons: `< <= > >=` and membership `{name} in [v1, v2, …]`, then `== !=` |
| | `&&` |
| loosest | `\|\|` |

So `!{done} || {retry}` is `(!{done}) || {retry}`, `{a} || {b} && {c}`
is `{a} || ({b} && {c})`, and `{x} + 1 > {y} * 2` compares the two
sums. Parentheses group as anywhere else.

A predicate evaluates per tuple, and three of its rules differ from the
statement language's operators of §[7](#sec-comparison). `&&` and `||`
evaluate their operands left to right and stop at the operand that
decides the result, so `{n} != 0 && {total} / {n} > 2` never evaluates
the division when `{n}` is zero. `!` negates a truth rather than
inverting bits. The operands of `&&`, `||` and `!`, and the predicate
as a whole, are read for their truth by the one rule of §[7.2](#sec-truth)
whatever their kind, so `where {region}` keeps a tuple whose `region`
is a non-empty string other than `"0"` and `"false"`, as `@if region`
in a tile and `if(region, …)` in a statement would.
Values compare as scalars by the one table of comparisons the statement
language reads (§[7](#sec-comparison-table)): numbers with numbers,
strings with strings by their bytes (ordered comparisons included),
booleans with booleans; a value is never equal to a value of another
kind, so `{name} != 2` holds for a string, and ordering values of
different kinds is an error. Where a statement knows both kinds when
the program is built and refuses such a comparison then, a predicate
knows an element's kind per tuple, and answers it.
comprehension_forms.md §10.9.1 specifies the evaluation in full.

A string in a predicate is quoted, as everywhere in the language:
`{region} == "us-east"` or `{region} == 'us-east'`. A bare word is a
name, never a string, and a predicate has no names beside its elements,
so `{region} == us-east` reads `us - east` as a subtraction of two names
that nothing supplies. The compile refuses it, under `pragma strict` or
not, saying a string is quoted.

Every name a source or a predicate reads is bound by the comprehension
or is a name of the scope the traversal opens in: a source reads the
elements of the clauses before it, a predicate its tuple's elements, and
both read the enclosing scope's wires, which the traversal captures when
it opens. A name that is neither is bound nowhere (comprehension_forms.md
§5 V3). The compile refuses it under every pragma (§[14](#sec-pragmas)),
naming it, where it is read, and the nearest name the comprehension
binds or the scope has. This holds for a predicate's names, a range's
bound (`0..zz`), a generator's argument (`pow2({zz})`) and a whole
source alike.

```polydat compile
input cycle: u64
for k in 1..10, region in ["us-east", "eu-west"] where {k} > 3 && {region} == "us-east" {
    x := hash(k)
}
```

`order <strategy>[/<n>]` permutes and optionally truncates;
the strategy names the text grammar accepts are `lex`, `reverse_lex`,
`diagonal`, `antidiagonal`, `extrema`, `shells`, `halton`, `sobol`, `lhs`,
and `shuffle`, plus the meta-form `space_filling(<halton|sobol|lhs>, …)`, as a
bare `name`, terse `name/N`, or keyword `name(arg=val, …)`. The keyword
form carries `seed=<u64>` for `shuffle` and `lhs`, the authored seed those
strategies derive their permutation from; any other strategy refuses a
seed. The keyword arguments are checked: `count` for `lex`,
`reverse_lex`, `diagonal`, `antidiagonal`, `halton`, and `sobol`;
`strata` for `extrema`; `origin` and `depth` for `shells`; `count` and
`seed` for `shuffle`, `lhs`, and `space_filling`. `origin` takes one
value, `outer`, which is the order `shells` walks when no origin is
written (the shells around the lattice center, from the outermost
inward; comprehension_forms.md §3.6), so `shells(origin=outer, depth=3)`
is `shells/3`; any other origin is a parse error. A keyword the
strategy does not read, a keyword given twice, a positional argument
the strategy does not take (only `space_filling` takes one, the
strategy it names), or a value that is not a whole number where one is
expected, is a parse error and never dropped; whether a `seed` is
accepted is decided from the strategy that runs, so
`space_filling(halton, seed=3)` is refused. The set is closed: a name outside it is a parse error that lists
the set and says so, and there is no form that names a function of the
author's own. An order after a `where` ranks only the tuples that pass,
by their positions in the unfiltered space, and keeps its truncation's
worth of them: `where {k} != 5 order extrema/1` is the most extreme
stratum any passing tuple is in (comprehension_forms.md §5 V5). An
order over a producer's order, `for sweep order shuffle` over `sweep :=
for u in 0.0..1.0 order halton/50`, orders that order's output: its
tuples as one axis in the order it selected them, so this shuffles the
50 points (comprehension_forms.md §3.6, §7.4).

<a id="sec-for-elements"></a>
### 16.3 Element types

Each element name is typed at compile time from its source:

| Source form | Element type |
|---|---|
| Integer literal list or `lo..hi` range | `u64` |
| Float literal list or continuous interval | `f64` |
| String literal list or string comprehension | `str` |
| Boolean literal list | `bool` |
| `partitions(...)`, `subdivide(...)`, a cursor's `<cursor>.partitions` | `ext` carrying `Partition` |
| A generator node call, or any other expression (`xs[1..3]`) | what a wire of its type yields: a list's elements, a scalar itself |
| A bound `Streamer` used as a source | `Streamer` |
| A wire of the enclosing scope, or an element an earlier clause binds (`for p in xs, q in p`) | what the value yields: a scalar itself, a vector's lanes (`f64` or `i64`), a `json` value's elements as `json`, a string's tokens as `dyn` |

An integer among floats widens the element to `f64`; a list mixing
numbers and strings is a compile error. The full table, with ranges
over computed bounds and projections, is
[The for Construct](for_traversal.md) §3.3.

```polydat compile
input cycle: u64
for a in 1..4, b in 10,20,30, c in 1.5,2.5, d in load,verify, e in true,false, p in partitions("*/2", 100) {
    x := hash(a)
}
```

<a id="sec-for-traversal"></a>
### 16.4 Traversals

The body is a statement list compiled once, at parent compile time, into
a child program keyed by the statement's lexical position. Every
statement kind is allowed inside it: bindings, `const`, cursors, module
calls, tiles, nested `for` statements, and nested producers. Element
names are typed inputs of the child; outer wires the body references
become inputs of the child with the parent's types; the only coordinate a body may
declare is `cycle`. The projection indents the body four spaces.

```polydat compile
input cycle: u64
for k in 1..4, limit in 10,20,30 {
    f := hash(k)
    g := u64_add(limit, k)
}
```

A cursor inside a body may be declared `over` an element; at activation
the cursor is narrowed to that partition and the body iterates the
slice:

```polydat compile
input cycle: u64
for p in partitions("*/4", 1000) {
    cursor rows = range(0, 1000) over p
    row := mod_in(cycle, rows.cursor)
}
```

Bodies nest; each level is one program, however many tuples flow, and a
nested comprehension may name the enclosing tuple's elements:

```polydat compile
input cycle: u64
for p in partitions("*/4", 1000) {
    outer := cardinality(p)
    for t in 0..20 {
        mid := u64_add(outer, t)
        for d in 0..50 {
            leaf := u64_add(mid, d)
        }
    }
}
```

<a id="sec-for-producer"></a>
### 16.5 Producers and derivations

`name := for <comprehension>` binds a `Streamer`. The binding is
`const`: the compiler lowers it to `const name := streamer("<payload>")`
over the resolved comprehension, so the wire's value is the
comprehension, held as an `ext` value. A traversal may name a producer instead of inline
text, and reads the producer's element names. A **derivation**,
`for <producer> where …` or `for <producer> order …`, applies the
algebra's filter and order to a producer bound earlier in the same
scope. It takes `where` and `order` in any number and order, as inline
comprehension text does (`for sweep where {k} > 1 where {k} < 5` is one
filter, comprehension_forms.md §7.2 F1), and derivations chain. A bare producer name alone in expression
position (`x := for sweep`) is a parse error, since it modifies nothing.

```polydat compile
input cycle: u64
sweep := for k in 1..4, limit in 10, 20, 30 order halton/5
for sweep {
    f := hash(k)
    g := u64_add(limit, k)
}
```

A derivation names the producer it starts from and adds a `where`, an
`order`, or both. The result is another producer, so a derivation can
be traversed, or derived from again:

```polydat compile
input cycle: u64
sweep := for k in 1..9, limit in 10, 20, 30
large := for sweep where {k} > 3
ordered := for large order lex
band := for sweep where {k} > 2 where {k} < 7 order reverse_lex where {limit} > 10
for ordered {
    f := hash(k)
    g := u64_add(limit, k)
}
for band {
    h := hash(k)
}
```

The full surface, with both readings, a producer traversal, an inline
traversal, and nesting, round-trips through `pp_file` byte for byte
(this block is not compiled: `myfunc` and `otherfunc` are not defined
here):

```polydat
sweep := for k in 1..4, limit in 10, 20, 30 order halton/5
for sweep {
    f := myfunc(k)
    g := otherfunc(limit, k)
}
for phase in load, verify, p in partitions("*/4", 1000000) {
    row := mod_in(cycle, p)
    for q in 1..2 {
        z := hash(q)
    }
}
```

```text
base     := for k in 1..100, limit in 1..100
boundary := for base where {k} == 1 || {k} == 100
sampled  := for base order halton/50
```

---

<a id="sec-tiles"></a>
## 17. Tiles

A **tile** is a compiled variate template: a skeleton of static bytes
with typed holes bound to wires ([Polytile](polytile.md)). A tile
statement has the shape of every other wire binding,
`modifier name : type := value`: `tile` is the modifier, the encoding
is the type of the document on the wire (its port type is `str`), and
`:=` binds the wire, so another tile reads it as `${doc!}` and a
binding as `f(doc)`. `:=` is mandatory in every body form; a header
without it is a parse error naming the tile.

```text
statement   ::= ... | tile_def

tile_def    ::= "tile" ident (":" encoding)? options? ":=" tile_body
encoding    ::= "json" | "text" | "csv"                (* default text *)
options     ::= "(" option ("," option)* ")"
option      ::= "delims" string string                  (* hole delimiters *)
             |  "sigil" string                          (* directive prefix *)
             |  "strict"
             |  "instring"

tile_body   ::= json_block                              (* json: balanced { } or [ ] *)
             |  heredoc                                 (* <<< ... >>> *)
             |  string_literal                          (* one-line tiles *)
```

The lexer captures a tile body **raw** after `:=`, as it captures the
text after `for`: a `json` body is a brace- or bracket-balanced block,
string-aware; a heredoc is everything between `<<<` and `>>>`; a string
literal is an ordinary Polydat string. A block body keeps the author's
layout but not the indentation of the statement around it (the common
leading whitespace of the lines after the first is removed), so a tile
inside a `for` body renders the same bytes as at top level; heredoc and
string bodies are exact.

<a id="sec-tile-template"></a>
### 17.1 The template grammar

Inside a body:

```text
hole        ::= open expr (":" type)? ("|" format)? ("!")? close
projection  ::= sigil "for" for_source ("sep" string)? "{" body "}"
branch      ::= sigil "if" expr "{" body "}" (sigil "else" "{" body "}")?
splice      ::= open tile_name close
escape      ::= open open                               (* a literal open delimiter *)
```

`open` and `close` default to `${` and `}`; `sigil` defaults to `@`;
all three are overridable per tile with `delims` and `sigil`. A **hole**
is a Polydat expression in the enclosing scope; `:type` declares the
hole's type by the `as` rule (§[10](#sec-casts)), `|format` is a printf
format spec applied before encoding, and `!` marks the hole raw (no
escaping). Named arguments inside a hole expression are not type
declarations. A **projection** repeats its body once per tuple of a
comprehension; `for_source` is the `for` construct's source surface
(§[16](#sec-for)), inline text or a bound producer, and the element
names are wires inside the body. A **branch** renders one of two bodies
by a condition of any type, read for its truth by the rule of
§[7.2](#sec-truth) ([Polytile](polytile.md) §5.8). A **splice** names another tile of the same
encoding and inlines its skeleton at compile time. A doubled open
delimiter is a literal open delimiter. The braces of a directive block
delimit it and whitespace padding them is not body; braces inside body
text are balanced, so JSON objects sit in a block unescaped; a hole
cannot appear in a directive header, but `{name}` interpolation may.

```polydat compile
input cycle: u64
tile t := "n=${cycle}"
```

Every body form, with a projection, a raw hole, and per-tile options,
round-trips through `pp_file` byte for byte (not compiled here: the
holes name wires this block does not define):

```polydat
tile doc : json := {
    "tenant": ${tenant_id},
    "samples": [ @for s in 0..4 { { "n": ${s} } } ]
}
tile load : text := <<<
INSERT ${keyspace} '${doc!}'
>>>
tile row : csv := "${a},${b}"
tile odd : text (delims "<%" "%>", sigil "#", strict) := "<%x%> #if c { y }"
```

<a id="sec-tile-typing"></a>
### 17.2 Typing, encodings, and the host forms

Every hole has a type known at compile time, from its declaration, else
its expression's inferred type, else the position's contextual
expectation, and the encoder for the hole is chosen by that type: in a
`json` value position a `str` wire is quoted and a number bare; inside a
string literal or an object key any type renders as escaped text; `csv`
fields are quoted when needed; `text` is the display form. A `json` tile
is checked at compile time as JSON with `0` in every hole. A projection's
comprehension must have bounded cardinality; a continuous source projects
only under a sampling order (`halton`, `sobol`, `lhs`, `shuffle`, or
`extrema`) with a count. Under `(strict)` or the compiler's strict mode, implicit adapters
at holes are rejected as they are on wires. The rules in full are
[Polytile](polytile.md) §4 and §5.

`name := polytile(encoding, body, options...)` and
`name := polytile_json(body, options...)` are binding forms the parser
rewrites into `tile` statements, so a host that holds only a string
lowers it to a tile as a program transform; the body is taken raw and
never evaluated. `tile` is a hard keyword; directives and delimiters have
no meaning outside a tile body.

---

<a id="sec-gaxioms"></a>
## 18. Foundations: the type rules and the six G-axioms

The grammar has thirteen expression constructors and eight statement
kinds. This section states the type rules (§[18.1](#sec-type-rules))
and the six structural commitments of the grammar, the **G-axioms**
(§[18.3](#sec-axiom-statements)), on which the substrate, compiler,
runtime, and embedding specifications depend. The axioms are **not**
optimizations: without them the contracts of those specifications
would not hold, and each axiom is stated with the contract that fails
in its absence.

<a id="sec-type-rules"></a>
### 18.1 Type rules

The type system is `PortType` (§[15](#sec-types)). Every well-formed
expression has an output type derivable from its structure.

```text
T-IntLit:     n ∈ integer literal          ⊢  n  :  U64
T-FloatLit:   n ∈ float literal            ⊢  n  :  F64
T-StringLit:  s ∈ string literal           ⊢  s  :  Str
T-BoolLit:    b ∈ {true, false}            ⊢  b  :  Bool
T-ArrayLit:   e_1 … e_n literals, n ≥ 1    ⊢  [e_1, …, e_n]  :  VecStr  (strings)
                                                            VecF64  (a float among them)
                                                            VecI64  (integers)
T-LitArg:     l a literal, reaching a port or a parameter of type T,
              l a value of T (§2.1, §2.6)  ⊢  l  :  T
              (a number of l's kind outside T's range: compile error;
               a literal of another kind keeps its own type above)
```

A literal has the type its rule gives where nothing else types it, and
`-n`, a negated integer literal, is `I64` by T-Neg. Where it reaches a
typed port or parameter it is a value of that type when it is one
(T-LitArg), as a starting value is (§[12](#sec-externs)): `i64_add(a,
2)` adds the `I64` `2`. `true` and `false` are the boolean literals
(§[2.6](#sec-bool)), never names.

`T-ArrayLit` gives a list literal one meaning wherever it is written: a
constant list of its elements' type, refused when an element is not a
literal number, string or `bool` (§[2.5](#sec-array-literals)). Where a list
type is declared, by a port, a parameter or a slot, T-LitArg types it
as that list, each element a value of the element type. An empty list
has no rule of its own and is typed only by T-LitArg.

```text
T-LocalIdent:  ident declared in this scope by `input`, `extern`,
               `cursor`, or a binding, with declared type T
               ⊢  ident  :  T

T-OuterIdent:  ident not declared in this scope but declared in some
               outer scope with type T (found by auto-extern at
               compile time)
               ⊢  ident  :  T

T-Unknown:     ident declared nowhere reachable
               ⊢  compile error
```

`T-OuterIdent` is the formal form of G1: an identifier the local scope
cannot resolve is searched up the chain, and if found an extern slot is
synthesised in the current scope's program.

```text
T-Call:        func declared (p_1: T_1, …, p_k: T_k) -> (out: U)
               args matched to p_1 … p_k by position and by name (§8),
               each arg_i : S_i with S_i ⊑ T_i (the widening relation,
               type_system.md §3; a literal by T-LitArg)
               ⊢  func(args)  :  U

T-Call-OverloadResolve:
               func an overload of forms S_1 … S_m, not variadic; R the
               forms every argument reaches, by its own type or a
               lossless adapter; S_i the earliest form of R (of all
               forms, when R is empty) agreeing with the most argument
               types by position
               ⊢  func(args)  :  U_i
               (a variadic overload, min and max, by T-MinMax, for a
                program's call and a host's call by name alike)

T-BinOp:       a : Str or b : Str ⊢  a + b  ≡  str_concat(a, b)  :  Str
               a, b : U64…U8, Bool
                                  ⊢  a + b  ≡  u64_add(a, b)  :  U64
                                     (each reaches the port widened;
                                      a Bool is 0 or 1)
               a, b : I64…I8, U32…U8, Bool; a or b signed
                                  ⊢  a + b  ≡  i64_add(a, b)  :  I64
               a : I64…I8, b : U64, b's value known at build ≤ i64::MAX
                                  ⊢  a + b  ≡  i64_add(a, to_i64(b)) : I64
               a : U64, b : F64   ⊢  a + b  ≡  f64_add(to_f64(a), b) : F64
               a or b : F64, F32, F16
                                  ⊢  a + b  ≡  f64_add(a, b)  :  F64
               a : U64, b : I64…I8 (b's value not known at build),
               or a or b : U128, I128
                                  ⊢  compile error
               (likewise − * / % with the _sub _mul _div _mod forms;
                & | ^ with _and _or _xor, Bool & Bool ≡ bool_and…,
                no f64 form; << >> by a's family alone)

T-Cmp:         a ⊙ b, ⊙ ∈ {== != < > <= >=}, a and b of one kind
                                  ⊢  a ⊙ b  :  Bool
                                     (two numbers: the u64_⊙, i64_⊙ or
                                      f64_⊙ of T-BinOp's family, refused
                                      where it is; two Strs: str_⊙; two
                                      Bools, two Jsons, two Bytes, two
                                      lists of one type: by value, the
                                      last three for == and != alone)
               a and b of two kinds
                                  ⊢  compile error (never equal, §7)

T-If:          if(c, a, b)        ⊢  select_T(c, a, b)  :  T
                                     (T = Str beside a Str, Bool for
                                      two Bools, the branches' type for
                                      two of one type with no number
                                      (select_value), else T-BinOp's
                                      family)
T-Logic:       a && b, a || b     ⊢  bool_and/bool_or(truth a, truth b) : Bool
T-Neg:         a : I64…I8, U32…U8, Bool
                                  ⊢  -a  ≡  i64_neg(a)  :  I64
               a : U64, a's value known at build ≤ i64::MAX
                                  ⊢  -a  ≡  i64_neg(to_i64(a))  :  I64
               a : F64, F32, F16  ⊢  -a  ≡  f64_neg(a)  :  F64
               a : U64 (value not known at build), U128, I128
                                  ⊢  compile error
T-MinMax:      min(a_1, …, a_n), n ≥ 1
                                  ⊢  min_T(a_1, …, a_n)  :  T
                                     (T of T-BinOp's family over all
                                      a_i; likewise max)
T-Not:         a : Bool           ⊢  !a  ≡  bool_not(a)  :  Bool
               a : U64…U8         ⊢  !a  ≡  u64_not(a)  :  U64
               a : I64…I8         ⊢  !a  ≡  i64_not(a)  :  I64
               a : F64, F32, F16  ⊢  !a  ≡  (a == 0.0)  :  Bool
               a : any other type ⊢  !a  ≡  bool_not(truth(a))  :  Bool

T-FieldAccess: source declared with type S, S projecting "field" : T
               ⊢  source.field  :  T
```

The operator rules depend on overload resolution: `add` exists as
`u64_add`, `i64_add` and `f64_add`, and the desugar picks by the
operands' family (§[6.2](#sec-arithmetic)). A cross-type operator causes an adapter from
the catalog to be inserted. A call to an overloaded name resolves the
same way, against the forms a node module registers for it
(`dsl::registry::Overload`): `vec_dot` over two `vec_f64` wires builds
`vec_dot_f64`, `vec_scale(v, 2)` over a `vec_f64` builds `vec_scale_f64`
and widens the integer, `vec_dot` over a `vec_f64` and a `vec_f32`
builds `vec_dot_f64` and widens the `vec_f32`, since the f32 form would
narrow, and over operands that reach every form equally, such as two
`vec_i32` lists, `vec_dot` builds its first form, `vec_dot_f32`, which
the adapters then reach. A source's field projections come from the
source binding's declared type, so the grammar does not enumerate them
(§[11.2](#sec-cursors)).

The rules cover every expression constructor, and there is no untyped
expression form, so G4 holds.

<a id="sec-soundness"></a>
### 18.2 Consequences of the rules

- **Type soundness.** A compiled expression has one inferred output
  `PortType`, and every runtime value written to that output satisfies
  it. Node metadata fixes the local port types; the assembler connects
  equal types, inserts a catalog adapter, or rejects the graph, and
  typed runtime writes perform the matching boundary check. So long as
  each node honours its declared metadata, a well-typed expression
  evaluates only to a value satisfying its inferred type — or to
  `Value::None`, the absence sentinel
  ([none_semantics.md](none_semantics.md)).
- **Cross-statement inference.** Statements compile in dependency
  order. A binding's right-hand side is inferred from literals,
  references, and node signatures, and its port type enters the
  environment the downstream statements are inferred against. An
  explicit declaration constrains that result. Unresolved references,
  incompatible constraints, and dependency cycles are compile errors.
- **Interpolation has a type.** Interpolation is parser desugaring, not
  an AST form. Every interpolated string lowers to `printf(...)` and
  has type `Str`, including a lone placeholder: `"{name}"` is a `Str`,
  while `name` without quotes is a typed passthrough
  (§[9](#sec-interpolation)).
- **`ext` stays opaque.** `PortType::Ext` is opaque to the grammar. No
  structural inference or implicit conversion looks inside an
  extension value; a reflected value supplies its own type identity,
  display, JSON projection, and field access. Extension-producing nodes
  still carry ordinary metadata, so lifecycle and purity classification
  operate on the node and its wires rather than on what the extension
  holds.

<a id="sec-axiom-statements"></a>
### 18.3 The six axioms

**G1 — Auto-extern as syntactic discovery.** *Every identifier
reference is classified local or outer-scope by the grammar, without
being syntactically distinguished by which one it is. The resolution
rule (`T-LocalIdent` then `T-OuterIdent`) is total and deterministic,
and an identifier not found locally is searched up the chain and
synthesised as an extern slot in the current scope's program.*

Under G1 the compiler finds a body's synthesis surface (the set of
extern slots synthesised for its outer-scope references) by walking
the body rather than by reading declarations, and `{name}`
interpolation uses the same rule: a host's `{k}` resolves to the
binding a bare `k` would. Without G1, every cross-scope dependency
would be declared by hand, doubling the surface and requiring an
update each time a body changes.

**G2 — Lifecycle declared at the surface.** *The binding modifiers
declare lifecycle. The compiler verifies the declaration against the
wire chain; it does not infer lifecycle from the expression's contents
(§[5](#sec-modifiers)).*

The const-binding contract checks the chain against the author's
declaration (a `const` reads no coordinate), and the hoisting pass, which separates work done once per
scope activation from per-cycle work, partitions on it. Without G2,
lifecycle would be inferred per call site, the analysis would have to
be richer, and the wire-chain check would have nothing declarative to
check.

**G3 — Scope-chain transparency.** *An identifier referencing an
outer-scope binding is written exactly like a local one. There is no
`outer` keyword, no parent qualifier, no ceremony: the author writes
`k` whichever scope binds `k`.*

The scope layers do not appear in the syntax, so an expression can be
embedded as written: a host can pass an expression that reads its
context without adapting the syntax. Without G3, every expression that
referenced another scope would have to name the substrate's layering.

**G4 — Port-typed expressions.** *Every well-formed expression has a
derivable output `PortType`. The rules of §18.1 are total: every
constructor has a rule, the rules compose, and no expression form
lacks an output type.*

Because both ends of every wire are typed, a mismatch is rejected or
repaired with an adapter at construction rather than at runtime, and a
returned value's type follows from the program's structure rather than
being discovered at runtime. Without G4, type checking would
move to runtime and the typed-result guarantee would become a runtime
concern.

**G5 — Two-lifecycle structural classification.** *Every wire is
classifiable Effectively-const (computed once per kernel, at build or
at initialization) or Dynamic (may change per cycle, or at every read
when volatile) by analysing the wire chain alone — the join of its
upstream cone's lifecycles, plus the declared modifiers of G2. A
`const` binding is effectively-const whatever its expression reads,
because it is evaluated at initialization, and so is an `extern` with
no default, which a binder writes before initialization (a `for`
body's tuple value or cascaded value). The classification does not
depend on runtime state or evaluation history. A node's constant
parameter takes any effectively-const value: one known at build is an
immediate the build folds, and one known only at initialization is the
node's per-kernel state, set then, in the same program
(§[8](#sec-calls)).*

The compiler relies on G5 to emit a partitioned program: one buffer
evaluated once at initialization, another per cycle. Without G5,
lifecycle would be discovered during evaluation, the partition could
not be compiled, and the cost-determinism guarantee would lose its
structural basis.

**G6 — One grammar for expressions and programs.** *A single
expression and a full multi-binding program are the same grammar: an
expression is a program of one anonymous output, and a program is a
sequence of named bindings. There is no expression grammar separate
from a program grammar.*

Consequently one compiler compiles a four-character expression and a
two-hundred-line kernel with no expression mode, and an embedded
expression can call every node a program can call. Without G6 a host
would choose between two grammars and the compiler would maintain two
pipelines.

**G6.i — Intrinsics are a closed parse-time set.** *A small fixed set
of forms that look like calls or values are intrinsics: the parser
recognises them and emits desugared graph shapes. The set is closed and
each member rewrites into registered library nodes or constant
emission, so the compiler receives nothing that an author could not
have written by hand.*

The set is the conditional in both spellings
(§[7.1](#sec-if-block)), literal promotion (§[8](#sec-calls)),
interpolation to `printf` (§[9](#sec-interpolation)), and the
`polytile` rewrites into `tile` statements (§[17](#sec-tiles)). Because
the set is closed, an embedded expression using `"x={y}"` compiles to
the graph the author could have written, so the embedding contract has
no special forms, and after parsing the compiler's main loop handles
only registered nodes. Without G6.i, parse-time desugars would have to live in
library code behind some "declare yourself intrinsic" mechanism, or the
grammar would grow constructs the compiler treats opaquely.

**G6.p — Precedence is a grammar-structural commitment.** *Infix
operators follow a stable Rust-like precedence, and parse-tree shape is
determined by it. The table (§[6.1](#sec-precedence)) is part of the
grammar's contract, not an implementation detail.*

An author can write `a + b * c < d & e` and predict the parse; a tool
that walks or rewrites the AST can rely on the shape; the type rules
operate on a determinate tree. Without G6.p, either everything needs
parentheses or the parse is implementation-defined and tooling needs
implementation-specific knowledge.

<a id="sec-axioms-compose"></a>
### 18.4 How they compose

```text
            Grammar
            G1 G2 G3 G4 G5 G6
              │
              ▼
        slot contract       ← G1+G4 → S1+T1
              │
              ▼
        compiler passes     ← G2+G5 → H1+CF1
              │
              ▼
        runtime model       ← G4+G5 → R1+D1
              │
              ▼
        embedding           ← G3+G6 → E1+E4
```

Each layer above the grammar states axioms of its own that depend on
grammar-level commitments. Without G1, the substrate's synthesis
surface would be discovered at runtime. Without G2, the two-lifecycle
classification would be made at runtime. Without G3, embedding would
need syntactic adaptation. The substrate relies on these commitments
instead of repeating them, so the six axioms are requirements, not
conveniences.

| Document | What it depends on the grammar for |
|---|---|
| [Composition Substrate](composition_substrate.md) | G1+G4 underwrite S1+T1; G3+G4 underwrite L1+L2; G5 underwrites L2's structural classification. |
| [Graph Compiler](graph_compiler.md) | G2+G5 underwrite H1+H2; G1 underwrites CF1; G4 underwrites NF1. |
| [Runtime Model](runtime_model.md) | G4 underwrites D1; G5 underwrites R1+D3; G3 underwrites L1's runtime realisation. |
| [Expression Engine](expression_engine.md) | G3+G6 underwrite E1+E4; G4 underwrites E2; G6 underwrites the expression-as-kernel correspondence. |
| [Evaluation Model](evaluation_model.md) | G2+G5 are the commitments the lifecycle taxonomy rests on. |
| [Scope Model](scope_model.md) | G1+G3 are the commitments for auto-extern discovery and parent-gated materialization. |
| [Wire Materialization](wire_materialization.md) | G1's auto-extern discovery is what the gradient classification operates over. |

---

<a id="sec-rejections"></a>
## 19. Rejection rules (summary)

The parser/compiler reject, with diagnostics:

- `const volatile` together, and any duplicate modifier
  (§[5.1](#sec-modifier-combos)).
- A type annotation on a binding that is not `shared`, and a `shared`
  initializer whose type does not widen to its annotation
  (§[5.2](#sec-shared-typed)).
- `input ()` — the empty input tuple (§[4.1](#sec-input-tuple)).
- `f64 as u64`, and any `as` pair the adapter catalog has no adapter for
  (§[10](#sec-casts)) — narrowing requires an explicit rounding node.
- A comparison of values of two kinds (a string and a number, a `bool`
  and a number, …), and an ordering of JSON values, byte strings or lists
  (§[7](#sec-comparison)).
- A call that gives an argument past its callee's parameters, a name the
  callee has no parameter of, a parameter twice, or leaves out a
  required one (§[8](#sec-calls)); a literal argument outside its port's
  or parameter's range; a module argument that does not widen to its
  parameter's type (§[13](#sec-modules)).
- A list literal with an element that is not a literal number, string
  or `bool`, of more than one of those kinds, or empty where nothing
  declares its type (§[2.5](#sec-array-literals)).
- A `bool` written as a number in a default, an initializer, a constant
  parameter or an argument (§[2.6](#sec-bool)), and a number wired to a
  `bool` port without `as bool` (§[7.2](#sec-truth)).
- Under `pragma strict`, a name a program reads and declares nowhere
  (§[4](#sec-inputs)).
- Under every pragma, a name a comprehension's source or predicate reads
  that the comprehension does not bind and the scope does not have, in a
  `for` statement, a producer, a `fold`'s source and a tile's `@for`
  (§[16](#sec-for), comprehension_forms.md §5 V3).
- An operator, an `if`, a `min` or a `max` over a `u64` and a signed
  integer whose `u64` is not a constant `i64` holds, and over a 128-bit
  integer (§[6.2](#sec-arithmetic)); `-x` over such a `u64` or a 128-bit
  integer (§[6.3](#sec-unary)).
- A module whose body answers an output in a type that does not widen
  to its declared type (§[13](#sec-modules)).
- A record where one value is wanted, an unknown member, a member of a
  value that is not a record, a destructuring longer than its record,
  an `if` over a record and anything but a record of its type, and a
  record argument of another type than its parameter's
  (§[8.1](#sec-records), §[13](#sec-modules)); a `type` declared twice in
  a scope, with no members, or with a member twice, and a type name that
  names nothing (§[15.1](#sec-record-types)).
- `_` as a name, and a hole anywhere but as a call's argument; a call
  with a hole outside a function-typed parameter; two holes of one name,
  a hole's alias that is a type; a function argument whose shape does
  not reach its parameter's type, and a value or a call with no hole
  where a function is taken; a function parameter read as a value, a
  function output, a function type as a member, a parameter or a result
  of a function type; a call of a function parameter with the wrong
  number or types of arguments; and a module that reaches itself,
  through its calls or a function argument (§[8.2](#sec-holes),
  §[15.2](#sec-function-types)).
- An `if` block without `else`, or with anything but `{` or `if` after
  `else` (§[7.1](#sec-if-block)).
- A `for` statement whose `{` is not on the comprehension's line; a bare
  producer name as a `for` expression; a traversal over a producer that
  is not bound in scope; a body declaring an `input` other than `cycle`;
  a literal list mixing numbers and strings (§[16](#sec-for)).
- A tile header without `:=`; an unknown encoding; an unterminated hole,
  block, or heredoc; a projection over a source of unbounded
  cardinality (§[17](#sec-tiles)).
- A bare expression that is not a complete statement (every top-level
  construct must be a statement).
- Undefined wire / unknown function (at validate). A forward reference
  is not rejected: statement order is free (§21), and the checked
  compile reports one as a warning.

> There is **no** “reserved word used as a name” error beyond the eight
> hard-unusable keywords and the reserved `_`, and **no** “chained dot rejected” error —
> chained field access is accepted (§[11.1](#sec-field-access)). Do not
> assume rejections this spec does not list.

---

<a id="sec-projection-summary"></a>
## 20. Appendix: projection canonicalization, at a glance

What “the syntax the runtime gives back” changes, relative to your input:

| You write | It projects as | Why |
|---|---|---|
| `y := x + 1` | `y := (x + 1)` | BinOps fully parenthesized |
| `name := "{a}-{b}"` | `name := printf("{}-{}", a, b)` | interpolation desugared at parse |
| `m := 0xFF` | `m := 255` | canonical integer rendering |
| `f := 60` (into f64 ctx) / `60.0` | `60.0` | integral floats keep `.0` |
| `input (a: u64, b: u64)` | `input a: u64` / `input b: u64` | tuple input desugared |
| `cursor q = range(0,1) over p` | `cursor q = range(0, 1) over p` | `over` retained |
| `out := if n > 0 { 1 } else { 2 }` | `out := if((n > 0), 1, 2)` | block `if` desugared at parse |
| `for k in 1..4 {` … | `for k in 1..4 {` … | the captured text is printed as written; the body indents four spaces |
| `tile t := "n=${ cycle }"` | `tile t := "n=${cycle}"` | the body is rendered from the template, so a hole is canonical like any other expression |

Everything in this table is exercised by the suite, which extracts
every <code>```polydat</code> block above, asserts idempotent
round-trip, compiles the <code>compile</code>-tagged ones, and proves
the **[↔ programmatic]** examples project identically to their
hand-built ASTs in
[`polydat_grammar_programmatic.md`](polydat_grammar_programmatic.md).

---

<a id="sec-productions"></a>
## 21. Appendix: the grammar in productions

The sections above state each form with a verified example. This
appendix lays the same grammar out as productions, for cross-reference
and for anyone writing a tool against it. The notation is EBNF-ish;
`ident` is `[A-Za-z_][A-Za-z0-9_]*` and `type_keyword` is any keyword of
§[15](#sec-types).

```ebnf
polydat_file   ::= statement*

statement      ::= input_decl
                |  binding
                |  module_def
                |  extern_port
                |  cursor_decl
                |  pragma
                |  for_stmt                   (* §16 *)
                |  tile_def                   (* §17 *)
                |  type_def                   (* §15.1 *)

input_decl     ::= "input" ident (":" type_keyword)?
                |  "input" "(" (ident (":" type_keyword)?)+ ")"

extern_port    ::= "extern" ident ":" (type_keyword | stream_type) ("=" expr)?
stream_type    ::= "stream" "(" (type_keyword | ident) ("," ("keep" ":" int_lit | "distributed" ":" bool_lit))* ")"

binding        ::= modifier* ident (":" (type | stream_type))? ":=" expr
                                          (* type: `shared` only; stream_type: `shared`, `:= []` *)
                |  "(" ident ("," ident)* ")" ":=" expr
modifier       ::= "const" | "shared" | "volatile"

module_def     ::= ident "(" typed_param_list? ")"   (* a module may have no parameters *)
                   "->" "(" (typed_param_list | ident ":" output_stream) ")"
                   ":=" "{" statement* "}"
output_stream  ::= "stream" "(" (type_keyword | ident) ")"   (* the module's one output, §12.1 *)
typed_param_list ::= typed_param ("," typed_param)*
typed_param    ::= ident ":" type             (* a function type and `for`: parameters only *)

type_def       ::= "type" ident ":=" (record_type | function_type)
type           ::= type_keyword
                |  ident                      (* a `type` alias *)
                |  record_type
                |  function_type              (* §15.2 *)
                |  "for"                      (* the comprehension type, §15.2 *)
record_type    ::= "{" member_decl ("," member_decl)* ","? "}"
member_decl    ::= ident ":" type
function_type  ::= "fn" "(" (type ("," type)*)? ")" "->" type   (* `fn() -> T`: no parameters *)
                |  "fn" "(" "..." ")" "->" type    (* variadic *)

pragma         ::= "pragma" ident
```

Statement order is not constrained syntactically; the compiler's
dependency analysis orders the resulting graph. An `input` declares a
coordinate slot advanced by the leading `put_coordinates` prefix, an
`extern` a typed non-coordinate slot; the tuple binding form is
destructuring sugar over a tuple-producing expression
(§[3.1](#sec-destructuring)).

```ebnf
expr           ::= ident
                |  int_literal
                |  float_literal
                |  string_literal
                |  array_literal
                |  bool_literal
                |  call_expr
                |  field_access
                |  member_access
                |  index_expr                 (* sugar, §6.4 *)
                |  cast_expr
                |  for_expr                   (* §16 *)
                |  bin_op_expr                (* sugar *)
                |  unary_expr                 (* sugar *)

call_expr      ::= ident "(" arg_list? ")"
arg_list       ::= arg ("," arg)*
arg            ::= arg_value                  (* positional *)
                |  ident ":" arg_value        (* named *)
arg_value      ::= expr
                |  hole                       (* §8.2: a function position only *)
hole           ::= "_" ("as" ident)?          (* the alias renames the open parameter *)

cast_expr      ::= expr "as" type_keyword     (* postfix; binds to the atom *)
field_access   ::= ident ("." ident)+         (* flattened: the wire a__b__c *)
member_access  ::= primary ("." ident)+       (* primary: a call or "(" expr ")" *)
index_expr     ::= postfix_base "[" expr "]"            (* vec_at(base, i) *)
                |  postfix_base "[" expr? ".." "="? expr? "]"   (* vec_slice(base, lo, hi) *)
                   (* the "[" on the line of the token before it; "..=" names an end *)
postfix_base   ::= primary | field_access | member_access | index_expr
bool_literal   ::= "true" | "false"

bin_op_expr    ::= expr bin_op expr
bin_op         ::= "+" | "-" | "*" | "/" | "%" | "**"
                |  "&" | "|" | "^" | "<<" | ">>"
                |  "==" | "!=" | "<" | ">" | "<=" | ">="
                |  "&&" | "||"

unary_expr     ::= "-" expr                   (* arithmetic negate *)
                |  "!" expr                   (* NOT by the operand's type, §6.3 *)

string_literal ::= ("\"" | "'") ( char | "{" expr "}" | "{{" | "}}" )* (matching quote)
array_literal  ::= "[" (expr ("," expr)*)? "]"   (* a constant of literals; else vec_of_<t>, §2.5 *)
```

Fifteen expression constructors, matching the AST: twelve that survive
parse as themselves (`Ident`, `IntLit`, `FloatLit`, `StringLit`,
`BoolLit`, `ArrayLit`, `Call`, `FieldAccess`, `Member`, `Cast`, `For`,
and `Hole`, only as a call's argument) and three sugar forms
(`BinOp`, `UnaryNeg`, `UnaryBitNot`) that desugar to calls. The block
form of `if` is not a constructor: the parser rewrites it to the
`if(…)` call before anything else sees it
(§[18.3](#sec-axiom-statements), G6.i), and an index or a slice to its
`vec_at` or `vec_slice` call (§[6.4](#sec-index)).

Three things this appendix deliberately does not cover. Tokenisation,
whitespace, and escape rules are the lexer's, sketched in
§[1](#sec-lexical) and definitive only in the code. What a named node
computes is the [library catalog](library_catalog.md)'s; the grammar
names the call form and stops. Parse-error recovery is the parser's
strategy, not a grammar commitment.

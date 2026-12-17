---
type: specification
title: Comprehension Forms
timestamp: 2026-09-27
description: "The comprehension algebra: constructors, closure and validity axioms, boundedness, algebraic equivalences, the operator IR, and dispense semantics."
tags: [iteration, language]
---

# Comprehension Forms

This document specifies the comprehension algebra: its constructors,
closure properties, validity axioms, metadata propagation rules,
optimizer rewrites, IR opcodes, consumption surfaces, and the
verification rule every rewrite is held to. Filtering, ordering,
union, lockstep zip, cartesian product, and bounded, unbounded, and
continuous sources are all written in one regular grammar, validated
by a small axiom set, and compiled to a small operator language whose
memory use is bounded except at explicitly declared materialization
barriers. The text surface that produces these ASTs is Polydat's own
`for` construct; §8 states how that surface maps onto the algebra.

**Related specifications:** [The Polydat Grammar](polydat_grammar.md)
§16, [The `for` Construct](for_traversal.md), [Cursor
Partitions](cursor_partitions.md), [Subcontext
Construction](subcontext_construction.md).

---

## 1. What a comprehension is

A **comprehension** is a value-producing expression whose value is
an ordered stream of **named tuples**. A tuple is one
`Vec<(String, Value)>` — a finite set of `(name, value)` pairs.
Across a single comprehension's dispense, every tuple has the
**same set of names** in the same order; only the values vary. To
**dispense** is to emit the comprehension's tuples, in order, to the
consumer pulling from it.

Comprehensions are *first-class*: the same constructors apply
whether the comprehension appears in a user-authored expression,
is bound to a wire and reused, is opened as a stream, or is the
subject of a static optimization pass.

### 1.1 Universe of values

Every operation in this algebra has the **same input and output
type**: comprehension. There is no `clause` type that's separate
from `comprehension`; a clause is a comprehension. There is no
"filtered comprehension" type distinct from "comprehension"; a
filter applied to a comprehension yields another comprehension.
Because of this closure property, any constructor's output is a
valid operand of any other constructor.

The value-level type is `comprehension`. The compile-time
metadata of each comprehension (its tuple shape, its
boundedness, its materialization-need) is **derived** from the
constructor and its operands, not declared independently.

---

## 2. The four feature stems

Polydat comprehensions cover four logically independent feature
stems. Each stem is one **constructor** in the algebra; combining
them is composition, not special-casing.

| Stem | Constructor | What it does |
|---|---|---|
| **Sources** | `clause` | A single named binding `var := source-expr`, where `source-expr` evaluates to a tuple stream of single-name tuples. |
| **Combination** | `cartesian`, `zip`, `union` | Combine N comprehensions into one with declared combination semantics. |
| **Selection** | `filter` | Drop tuples that fail a predicate. |
| **Permutation** | `order` | Reorder (and optionally truncate) the dispense stream. |

Every other comprehension feature — sequences, ranges, bounded /
unbounded sources, parallel-zip, destructure, where-chains, order-
chains — is expressible as a use of one or more of these four
constructors. The constructors are the **minimal closed set**
under composition.

### 2.1 Rationale for exactly four

- **Sources** are leaves of the operator tree. Without them, the
  tree has nothing to compose over.
- **Combination** is the multi-operand combinator family. The
  three combination shapes (cartesian product, zip, concatenation)
  are mutually irreducible — each describes a distinct way to
  fuse N tuple streams into one. None is expressible as a
  composition of the others. (Cartesian is N-dim; zip is 1-dim
  diagonal of an N-dim cartesian, so technically reducible to
  `filter(cartesian(...), is-diagonal)` — but that costs O(N^k)
  evaluation for a 1/N^(k-1) survival rate. Zip is a separate
  constructor because of that performance contract.)
- **Selection** filters; it has no expressive substitute. `filter`
  can be emulated by `cartesian` against a predicate-derived
  source, but that is a re-encoding, not a derivation.
- **Permutation** reorders. It is the only operator that changes
  the *sequence* of dispense without touching the set of dispensed
  tuples (when un-truncated) or their values (ever).

---

## 3. Constructors in detail

The algebra has **six constructor forms**: one source, three
combinators, two modifiers. Every comprehension AST is a tree
whose nodes are one of these six.

### 3.1 `clause(name, source)` — leaf source

```text
clause(k, 1..10)
```

Produces a **stream** of single-name tuples
`(k=1), (k=2), ..., (k=9)`.

- `name`: a string identifier; becomes the tuple key.
- `source`: an expression compiled to either a **discrete
  stream producer** (yielding one `Value` per `advance()`) or
  a **continuous measure** (a bounded or unbounded real
  interval with a defined measure, sampled rather than
  enumerated). Discrete sources cover literal comma lists, Polydat
  integer/string ranges, generator functions, stdlib helpers,
  parameter references, set operators, etc. Continuous sources
  cover bounded real intervals
  (`0.0..1.0`, `-3.14..3.14`; both ends are numeric literals, and the
  text grammar has no open-ended interval), plus named measures, which
  carry unbounded support: `normal(0, 1)` in the text,
  `Source::Distribution` in the algebra, each sampled as its own
  measure and optionally restricted to an interval
  (`exponential(1) on 0.0..1.0`).
  Discrete sources that are inherently finite expose
  their cardinality up front; computed-on-demand discrete
  sources expose `Unbounded` or an `at-most` hint; continuous
  sources expose their measure class (see §6.1).

**Continuous intervals and measure parameters.** A continuous interval
has a lower end below its upper end and no NaN end. Inverted
(`1.0..0.0`) it holds no point, and empty (`1.0..1.0`) or one point
(`1.0..=1.0`) it has zero length, so no measure on it can be
normalized to draw from: V8 refuses each, for a uniform source and for
the interval a measure is restricted to (`normal(0, 1) on 1.0..0.0`),
naming the interval (§5). A source that is one value is a list,
`[1.0]`. Each measure's parameters have a domain, and a parameter
outside it is refused when the source is parsed, naming the measure,
the parameter, its domain and the value
(``the measure `exponential`'s parameter rate is a finite number greater
than 0; found -2.0``):

| Measure | Domain |
|---|---|
| `normal(mean, stddev)` | mean finite, stddev > 0 |
| `exponential(rate)` | rate > 0 |
| `pareto(scale, shape)` | scale > 0, shape > 0 |
| `beta(alpha, beta)` | alpha > 0, beta > 0 |
| `log_normal(mean, stddev)` | mean finite, stddev > 0 |
| `gamma(shape, scale)` | shape > 0, scale > 0 |
| `uniform01()` | no parameters |

Every boundary is excluded: at zero a spread collapses the measure to
a point, which is not a continuous measure, and a rate, scale or shape
of zero has no density; below zero the formulas draw a mirrored or
undefined measure rather than the one named. An interval end is
serialized exactly whatever float it holds: a finite end as a number,
and in JSON, which has no number for them, `inf`, `-inf` and `NaN` as
those strings.

A clause over a discrete range, one over a uniform interval, and one
over each measure, each continuous space sampled by an order (V8):

```polydat compile
input cycle: u64
for k in 1..10 {
    x := hash(k)
}
for u in 0.0..1.0, g in normal(0, 1), e in exponential(1) on 0.0..1.0 order halton/8 {
    y := f64_add(u, g)
}
for b in beta(2, 5), l in log_normal(0, 1), m in gamma(2, 1), p in pareto(1, 3), z in uniform01() order sobol/4 {
    w := f64_add(b, z)
}
```

The refused intervals and measure parameters, each with its message:

```text
for x in 1.0..0.0 order halton/4 { … }                   # V8: continuous source: clause `x`: the interval [1.0, 0.0) is inverted: its lower end is above its upper end
for x in 1.0..1.0 order halton/4 { … }                   # V8: continuous source: clause `x`: the interval [1.0, 1.0) has no width: a continuous source needs a lower end below its upper end (one value is written as a list, `[1.0]`)
for x in normal(0, 1) on 1.0..0.0 order halton/4 { … }   # V8: continuous source: clause `x`: the interval [1.0, 0.0) is inverted: its lower end is above its upper end
for x in exponential(-2.0) order halton/4 { … }          # clause "x" source "exponential(-2.0)" failed to parse: the measure `exponential`'s parameter rate is a finite number greater than 0; found -2.0
for x in normal(0, 0) order halton/4 { … }               # clause "x" source "normal(0, 0)" failed to parse: the measure `normal`'s parameter stddev is a finite number greater than 0; found 0.0
for x in normal(1, 2, 3) order halton/3 { … }            # clause "x" source "normal(1, 2, 3)" failed to parse: the measure `normal` takes 2 parameters (mean, stddev), each a finite number; found `normal(1, 2, 3)`. Write `normal()` for the standard measure or `normal(mean, stddev)`
for x in uniform01 on 0.0..1.0 order halton/3 { … }      # clause "x" source "uniform01 on 0.0..1.0" failed to parse: `uniform01` is the name of a measure, and a measure is written as a call: write `uniform01()`
```

**Streaming is the default.** A clause does NOT pre-materialize
its source. Discrete sources are stream producers; a clause's
per-tuple cost is one `advance()` call plus the cost of
materializing one `Value`. Continuous sources are measures, not
streams — a clause over a continuous source cannot enumerate
on its own; it must be wrapped in a sampling order (V8 in §5)
that turns the continuous measure into a finite ordered
traversal. The rest of the algebra is built on this choice: §6
gives the propagation rules under which every composition streams
by default, and §10 gives the optimizer rewrites that preserve
streaming through combinators that would naïvely materialize.

**Tuple shape:** `[(name, Value)]` — one entry, one name.
**Cardinality:** equals the source's declared cardinality; may
be `Bounded(n)`, `BoundedAtMost(n)`, `Unbounded`, or
`Continuous { intervals, measure }` (see §6.1).
**Per-tuple memory:** O(1) above the source's own per-tuple
state. No buffering at the clause level.

#### 3.1.1 Source resolution — the bound sequence

A clause's `source` is resolved into a **bound sequence** — the
ordered `Vec<Value>` the clause iterates, binding `name` to each
element — by `iteration::comprehension::eval::evaluate_spec(spec_text,
&dyn Lookup)` against a `Lookup` view of the enclosing scope (a
`PolydatKernel` or a `Layered` prefix over it), which reads a name as
its declared type reads it (§9.6, "One scope resolution"). The only structural
operation resolution performs is **peeling exactly one level**:

- A *sequence form* (`[…]` list, `a..b` range, a generator, a
  set-op, a sequencer, a cursor) is already a sequence; iterating
  it binds each top-level element.
- A resolved *value* `V` either has an **iteration interior**
  (§3.1.2) — peeling binds each interior element, one level deep —
  or it does not, in which case the whole value is bound as a
  single element.

One-level peeling keeps "iterate the interior of `V`" distinct
from "pass `V` whole": a
list-of-vectors peels to *vectors* (each bound as-such); a single
vector peels to *scalars*. Nothing flattens twice; no form
flattens more than another.

A source that is none of the forms is one Polydat expression. When
its evaluation fails, a text that is a bare comma list of literals
(`1, 10, 100`, `a, b, c`) is read as that list; any other text
reports the expression's own error, in its class (expression_engine.md
§6): a source over a dataset that is not there,
`matching_profiles('nope', '')`, is ``'matching_profiles('nope', '')'
could not be computed at build: dataset_group_open: failed to resolve
'nope': …``, with nothing said of lists. Only a text that does not
parse as an expression and has a comma outside every bracket and string
(`1, 2 +`), a list its author may have meant, adds what a literal list
holds to its parse error.

The parser-/resolver-layer **surface** for the source position —
which syntactic forms exist and how an author selects peel vs.
no-peel — is the `for` construct's source surface
([The Polydat Grammar](polydat_grammar.md) §16.2); this section
specifies the resolution **semantics** that surface maps to.

#### 3.1.2 The `iteration_interior` predicate

The peel/wrap decision is made in exactly one place,
`polydat_core::iteration::comprehension::source_values::iteration_interior(&Value) ->
Option<Vec<Value>>`; the evaluator has no per-type peeling of its
own. `Some(interior)` ⇒ iterable, peel one level; `None` ⇒
iteration scalar, wrap as a singleton.

| `Value` | interior |
|---|---|
| `VecF32` / `VecF64` / `VecF16` / `VecI8` / `VecI16` / `VecI32` / `VecI64` (native vectors) | the element values (numeric) |
| `VecStr` (a list of strings) | the strings, each a `Str` shared with the list |
| `Reg128` with a lane-typed view (`I8x16` … `F64x2`) | the lane values (numeric) |
| `Json` that is an array | the element values (each a `Json` value) |
| `Ext` exposing a `PartitionList` ([Cursor Partitions](cursor_partitions.md)) | the partition entries |
| `Str` | its **string-comprehension tokens** (§3.1.3) |
| `U64` / `I64` / `U128` / `I128` / `F64` / `Bool` / `Bytes` / `Handle` / `None` / non-array `Json` / opaque `Ext` / `Reg128` with the `Raw` view | none (scalar) |

**String position is resolved at parse, not in the predicate.**
Quote-kind is resolved at the **source-text layer**: the parser
turns a single-quoted source into a one-element literal, and the run
time does the same for one that holds a placeholder (§3.1.3), so a bare
`Value::Str` passed to `iteration_interior` is always meant to be
iterated, and the predicate is a pure function of the value. A
whole-string binding is written with the no-peel form `x in [s]` or a
single-quoted source (§3.1.3), both resolved before the predicate
runs.

#### 3.1.3 Source forms

| Form | Resolves to | Peel-one-level binds `x` to |
|---|---|---|
| `x in [S]` | `[S]` | `S`, whole (no-peel) |
| `x in [S…]` / `[S...]` | `S`'s interior | each interior element (spread; a non-iterable `S` is a hard error) |
| `x in [a, S…, b]` | `a`, `S`'s interior…, `b` | each, in order |
| `x in [a, b, c]` | the element values | each element |
| `x in "a, b; c"` (double-quoted) | tokens `["a","b","c"]` | each token |
| `x in 'a, b; c'` (single-quoted) | `["a, b; c"]` | the whole string, once (atomic) |
| `x in S` (relaxed / bare) | infers: if `S` has an iteration interior → as `[S…]`; else → as `[S]` | each interior element, or `S` whole |

Every form of the table, over a `vec_u64` wire `xs` and a string wire
`s`, and a `vec_u64` and a `vec_bool` wire as bare sources, each peeled
to its elements:

```polydat compile
input cycle: u64
extern xs: vec_u64 = "[1, 2, 3]"
extern s: str = "a, b; c"
extern flags: vec_bool = "[true, false]"
for a in [xs], b in [xs…], c in [0, xs..., 9], d in [1, 2, 3], e in "a, b; c", f in 'a, b; c', g in xs, h in s {
    y := hash(cycle)
}
for f in flags, z in xs {
    w := u64_add(z, cycle)
}
```

**String-comprehension striping**
(`polydat_grammar::comprehension::source::split_string_comprehension`
/ `polydat_core::iteration::comprehension::source_values::strip_string_tokens`,
double-quoted only): split on runs of
**comma, semicolon, and ASCII whitespace**; every other character
— notably `:` (k:v tuples), `.` (floats), `-`, `/` — stays inside
the token. Each token is typed like a literal-list element
(`u64` / `f64` / `bool` / else `Str`), so `"1, 2, 3"` yields
numeric values and `"a:1, b:2"` yields `:`-tuple strings for the
next layer to peel. A single-token double-quoted string
degenerates to the no-peel singleton for free (`"OTHER"` →
`["OTHER"]`). The parse-time (`source_parser`) and runtime (`eval`)
paths use this same separator rule, so they always split a string
identically.

`{name}` interpolation is **orthogonal to quote-kind**: it runs on
both quote kinds in both positions, so interpolate-and-atomic
(`t in 'table_{region}'`) and interpolate-then-strip
(`t in "a_{x}, b_{x}"`) both work. Quote-kind selects *only* the
iteration interior of a source-position string. The parser hands a
quoted source that holds a placeholder to the run time
(`Source::Generator`), which substitutes inside the quotes and then
applies the quote kind; a quoted source that holds none is a literal
baked at parse time. An escaped brace (`\{`, `\}`) is written as the
brace: `'a_\{b\}'` is the string `a_{b}`. A quoted source that holds a
placeholder reads the names in it like any other source: V3 checks
them (§5), and a coordinate stream refuses one that reads an earlier
element or a name of the enclosing scope (§9.5.2).

**Literals in a source.** A number in a source list, a bracketed list,
a bare scalar, a range's bounds and its step, and in a predicate's
membership list (`{k} in [0x1, 2]`) is read by the expression lexer's
rules (polydat_grammar.md §2.3), so it is the number an expression
reads: `0x10` is 16, `1K` is 1000, `2Mi` is 2097152, `5m` is the float
0.005, and `-1` is the `i64` `-1`. A word that is not a number is a
string in a bare list (`a, b, c`, §3.1.4); an element with a blank or a
`#` in it (`a, j in`) is no word, and the text is no bare list but an
expression, as any other source text is. A literal the lexer refuses
(`0x` past `u64`, an SI product past `u64`) and a negated integer below
`i64::MIN` are refused when the source is parsed, never read as words.
(A token of a double-quoted string comprehension is typed as the
run time strips it, above, decimal only.)

A literal list's element has the one type its values take by the
operator families of polydat_grammar.md §6.2, each literal a constant:
integers that are all at least 0 are `u64` (`1, 2`); integers with a
negative one are `i64` (`-1, 2`), unless one is above `i64::MAX`, which
no integer type holds beside a negative, and the list is refused; a
float makes the list `f64` (`5m, 1` is 0.005 and 1.0); a `bool` among
numbers is the number `0` or `1` (`true, 2` is `u64`); `bool`s alone
are `bool` and strings alone `str`. A string beside a value of
another kind is refused (`the list mixes u64 and str values`, naming
the kinds in the order the list holds them).

```text
for k in 1, "a" { … }                        # element 'k': the list mixes u64 and str values; a comprehension element has one type
for k in [-1, 18446744073709551615] { … }    # element 'k': the list holds -1 and 18446744073709551615, and no integer type holds every value of both: 18446744073709551615 is past i64::MAX
```

**Ranges.** A range of integer literals, `lo..hi`, `lo..=hi`,
`lo..hi..step` or `lo..hi step s`, yields `lo, lo + step, …` while
the values are short of `hi`, or reach it for `..=`, in the step's
direction: a negative step walks down (`10..0 step -3` is 10, 7, 4, 1)
and a step that runs away from the end yields nothing; a range the build
counts as empty compiles with a warning that says why (§5.8). Its element is
`i64` when a value is negative (`-2..1` is −2, −1, 0) and `u64`
otherwise. A range of float literals is a continuous interval. A step
of 0 never reaches the end and is refused when the source is parsed,
whether the bounds are literals or are computed (`1..4 step 0`, `0..{n}
step 0`: `the range ... has a step of 0`); a computed step that is 0 is
refused when the range is evaluated. A range whose bounds or step are
computed (`0..{n}`, `1..(2 * {k})`, `0.0..{f} step 0.5`) is evaluated
when the traversal opens, by the same rules over the bounds' types: a
float makes it `f64`, a signed integer `i64`, and it is `u64`
otherwise; a float bound or step that is not finite is refused.

Each bound and the step is an expression of the language, so a bare
name in one is the reference it is anywhere in a source (§3.1.4), the
wire, constant, parameter or earlier element it names, alone or in an
expression: `0..n` is `0..{n}`, `k..=n step s` is `{k}..={n} step {s}`,
and `1..(2 * k)` is `1..(2 * {k})`. It is read wherever a comprehension
is written, a `for` statement and its body, a producer, a `fold`'s
source, a module's `for` argument, a tile's `@for`, and a module body,
where a bare bound naming a parameter reads the caller's argument as
the placeholder does. A bare bound that names nothing the scope has
is refused at build, as such a placeholder is (§5 V3).

Each range form, with literals the expression lexer reads, a bound read
from the scope, and bounds read from an earlier clause, as placeholders
and bare:

```polydat compile
input cycle: u64
extern n: u64 = 6
extern s: u64 = 2
for a in 1..10, b in 1..=10, c in 0..20..5, d in 10..0 step -3, e in -2..1, f in 0..{n}, g in 0x10..1K, h in 0..n step s {
    y := hash(a)
}
for k in 1..4, j in 0..{k}, r in 1..(2 * {k}), q in k..=n, p in 0..(k + 1) {
    z := u64_add(k, j)
}
```

```text
for k in 1..4 step 0 { … }     # clause "k" source "1..4 step 0" failed to parse: the range `1..4 step 0` has a step of 0, which never reaches its end; a step is a nonzero number
for k in 0..{n} step 0 { … }   # clause "k" source "0..{n} step 0" failed to parse: the range `0..{n} step 0` has a step of 0, which never reaches its end; a step is a nonzero number
```

**Named generators.** A *named generator* is a call in source
position that expands its arguments into a finite list of values
(`iteration::comprehension::eval::NamedGenerator`). Each argument is
an expression, whose placeholders that are whole operands are bound
to the values they read (§3.1.5): `fib({n})` reads `n`'s value, never
its text. An argument named `n`, and the `max` of `fib_until` and
`pow2_until`, is an integer at least 0, a `u64` or an `i64`; every
other argument is any number. A `bool`, a string, a float where an
integer is read, and any other value are refused, naming the value
and its type. The table lists every named generator.

| Call | Yields | Example | Ends | Count |
|---|---|---|---|---|
| `fib(n)` | the first `n` Fibonacci numbers, starting `1, 1`; `n` is at most 93 | `fib(8)` → 1, 1, 2, 3, 5, 8, 13, 21 | not applicable | `n` |
| `fib_until(max)` | the Fibonacci numbers up to `max`, starting `1, 1` | `fib_until(50)` → 1, 1, 2, 3, 5, 8, 13, 21, 34 | `max` is yielded when it is a Fibonacci number | the number of terms up to `max`; 0 for `max` 0; 93 for `max` `u64::MAX` |
| `pow2(n)` | `2^0` through `2^(n-1)`; `n` is at most 64 | `pow2(6)` → 1, 2, 4, 8, 16, 32 | not applicable | `n` |
| `pow2_until(max)` | the powers of two up to `max` | `pow2_until(100)` → 1, 2, 4, 8, 16, 32, 64 | `max` is yielded when it is a power of two | `floor(log2(max)) + 1`; 0 for `max` 0 |
| `binomial(n)` | row `n` of Pascal's triangle, `C(n, 0)` through `C(n, n)`; `n` is at most 67 | `binomial(4)` → 1, 4, 6, 4, 1 | both `C(n, 0)` and `C(n, n)` | `n + 1` |
| `geometric(start, factor, n)` | `n` floats `start · factor^i`; `factor` is positive and finite | `geometric(1, 10, 4)` → 1, 10, 100, 1000 | not applicable | `n` |
| `geometric_until(start, factor, max)` | the floats `start · factor^i` up to `max`; `factor` is finite and greater than 1; nothing when `start ≤ 0` | `geometric_until(1, 10, 1000)` → 1, 10, 100, 1000 | `max` is yielded when a term equals it | the number of terms up to `max` |
| `linear_starts(start, end, n)` | the starts of `n` equal steps from `start` to `end`: `start + i · (end − start) / n` | `linear_starts(0, 1, 4)` → 0, 0.25, 0.5, 0.75 | `start` included, `end` excluded | `n` |
| `linear_steps(start, end, n)` | `n` evenly spaced floats from `start` to `end`: `start + i · (end − start) / (n − 1)`, with the last term `end` itself; `n` = 1 yields `start` | `linear_steps(0, 1, 4)` → 0, 1/3, 2/3, 1 | both included, exactly as given | `n` |
| `log_steps(start, end, n)` | `n` floats evenly spaced in logarithm from `start` to `end`: the first term is `start` and the last is `end`, each exactly as given, and the terms between are `exp` of evenly spaced logarithms; `start` and `end` are positive; `n` = 1 yields `start` | `log_steps(1, 1000, 4)` → 1, 9.999999999999998, 99.99999999999996, 1000 | both included, exactly as given | `n` |

`fib`, `fib_until`, `pow2`, `pow2_until`, and `binomial` yield
integers of type `u64`; the other five yield floats of type `f64`. A
generator integer above `i64::MAX` is a `u64` on every surface: the
compile's literal of it is unsigned (§10.7.7), and a stream dispenses
it as `U64`. A `start` greater than `end` yields a descending sequence
(`linear_starts(1, 0, 4)` → 1, 0.75, 0.5, 0.25). A count of 0 yields
nothing, and the clause is empty.

Every named generator, and one whose argument a placeholder reads:

```polydat compile
input cycle: u64
extern n: u64 = 6
for a in fib(8), b in fib_until(50), c in pow2(6), d in pow2_until(100), e in binomial(4) {
    y := u64_add(a, e)
}
for f in geometric(1, 10, 4), g in geometric_until(1, 10, 1000), h in linear_starts(0, 1, 4), i in linear_steps(0, 1, 4), j in log_steps(1, 1000, 4), k in fib({n}) {
    z := f64_add(f, j)
}
```

The limits of `fib`, `pow2`, and `binomial` are where their terms
leave `u64`. Term 93 of the Fibonacci sequence,
12200160415121876738, is the largest that fits, and term 94 is past
`u64::MAX`. The 64 powers `2^0` through `2^63` fit, and term 65,
`2^64`, does not. Every coefficient of rows 0 through 67 fits, and row
68 is the first with one past `u64::MAX`, `C(68, 31)`. A call past its
limit is refused, never cut short or saturated.

A call with no free names is evaluated at compile (§10.7.7), so its
clause reports `Bounded(count)` with the count the table gives. A
call whose arguments interpolate a coordinate or another name is
`Unbounded` until the scope that binds the name evaluates it.

A call is an error when:

- it has the wrong number of arguments (`fib(n): expected 1 argument,
  got 2`);
- an integer argument is negative, a float, or not a number
  (`fib.n: expected non-negative integer, got '-1' (i64)`, `fib.n:
  expected non-negative integer, got 'true' (bool)`), or another
  argument is not a number (`geometric.start: expected numeric, got
  'a' (str)`);
- a term passes `u64::MAX`, naming the call, its first term past
  `u64::MAX`, and the largest valid argument (`fib(94): term 94 is past
  u64::MAX; fib.n is at most 93`, `pow2(65): term 65, 2^64, is past
  u64::MAX; pow2.n is at most 64`, `binomial(70): term C(70, 28) is past
  u64::MAX; binomial.n is at most 67`);
- the `factor` of `geometric` is zero, negative, or not finite
  (`geometric.factor: expected a positive, finite number, got 0`);
- the `factor` of `geometric_until` is 1 or less, or not finite
  (`geometric_until.factor: expected a finite number greater than 1,
  got 1`);
- a bound of `log_steps` is zero or negative (`log_steps.start:
  expected a positive number, got 0`);
- the count cannot be allocated (`geometric(1, 2, 99999999999999)`).

Each refusal whose arguments are constants, as the compile reports it:

```text
for k in fib(1, 2) { … }                  # fib(n): expected 1 argument, got 2
for k in fib(-1) { … }                    # fib.n: expected non-negative integer, got '-1' (i64)
for k in fib(true) { … }                  # fib.n: expected non-negative integer, got 'true' (bool)
for k in geometric("a", 2, 3) { … }       # geometric.start: expected numeric, got 'a' (str)
for k in fib(94) { … }                    # fib(94): term 94 is past u64::MAX; fib.n is at most 93
for k in pow2(65) { … }                   # pow2(65): term 65, 2^64, is past u64::MAX; pow2.n is at most 64
for k in binomial(70) { … }               # binomial(70): term C(70, 28) is past u64::MAX; binomial.n is at most 67
for k in geometric(1, 0, 4) { … }         # geometric.factor: expected a positive, finite number, got 0
for k in geometric_until(1, 1, 10) { … }  # geometric_until.factor: expected a finite number greater than 1, got 1
for k in log_steps(0, 10, 4) { … }        # log_steps.start: expected a positive number, got 0
for k in concat(1..3, pow2(65)) { … }     # pow2(65): term 65, 2^64, is past u64::MAX; pow2.n is at most 64
```

When the error is reported depends on where the arguments come from. A
call whose arguments are constants once the compile's scope has
interpolated them is evaluated when the comprehension compiles, and a
failure is a compile error of the statement that holds it, naming the
call and its argument; a call nested in another source call
(`concat(1..3, pow2(65))`) is checked the same way. A call whose
arguments interpolate a coordinate, a wire, or an extern is evaluated
when the stream or traversal over it opens, and its error is reported
then. [Illustrations](../tutorials/illustrations.md), "Named
generators", runs every generator and two failing calls.

#### 3.1.4 Bare identifiers are references; parse-bake vs. eval-defer

List-comprehension-sugar elements and bare sources are parsed by
the **core Polydat expression grammar** — the same grammar used
for bindings and read by `polydat::dsl::refs` — with no bespoke
list-element dialect. Consequently, a **bare identifier in source
position is a wire/param/const reference**, not a string literal,
and a bare word is never coerced to a string. `mnc in mnc_values`
resolves `mnc_values` against the kernel exactly as
`mnc in {mnc_values}` would (§3.1.5), then peels/wraps via
`iteration_interior`. The only string literal is a quoted string.

```polydat compile
input cycle: u64
extern mnc_values: vec_u64 = "[310, 311]"
for mnc in mnc_values, m2 in {mnc_values} {
    y := u64_add(mnc, m2)
}
for p in a, b, c, q in [10, 20] {
    z := hash(q)
}
```

The same bare source with nothing to resolve it is refused at build,
under `pragma strict` or not, and so is one a letter away from a name
the scope has, which the refusal suggests:

```text
for mnc in mnc_values { … }   # V3: `mnc_values` read by clause 'mnc' in `mnc_values` is bound neither by the comprehension nor by the scope it is evaluated in
for mnc in mnc_value { … }    # with mnc_values in scope: V3: `mnc_value` read by clause 'mnc' in `mnc_value` is bound neither by the comprehension nor by the scope it is evaluated in; did you mean `mnc_values`?
```

A single bare-identifier source that resolves to no
wire/const/param/outer-iter-var is never bound as its own name. In a
comprehension it is refused at build (§5 V3); the standalone
`evaluate_spec` refuses it with a quoting
hint (`… did not resolve … if you meant the literal string "X",
quote it: "X"`). The compatibility
rule for an unbracketed bare *label list* `a, b, c` retains
string-token striping. The exact parser acceptance boundary is a
tested contract of the source parser: a change to what it accepts is
a change to this rule.

**Where the work happens (parse vs. eval).** `source_parser`
splits the `[…]` form into two compilation paths:

- A **pure-literal** bracket list (numbers / bools / quoted
  strings, no spread, no bare reference) bakes to `Source::Literal`
  at parse time with a static cardinality.
- Any other bracket list, with a **bare-identifier reference**, a
  **placeholder**, an expression, or a `…` / `...` **spread**, defers
  to `Source::Generator`, which
  holds the bracket text verbatim. The runtime evaluator
  (`eval::try_eval_bracket_list`) resolves each element against the
  kernel and applies one-level spread peeling. Deferral lets a
  list element reference a wire, or splice a list-valued param,
  whose value is not known until scope-init.

**Validator support.** `Comprehension::referenced_source_names()`
(`ast.rs`) walks every leaf `Source` and returns the free names
its specs reference — `WorkloadParamList` names directly, and for
a `Generator` spec both the grammar-parsed free identifiers
(`concat(foo)` → `foo`) and `{name}` interpolation placeholders —
so the workload validator's declared-but-unreferenced check sees a
bare source reference exactly as the kernel compiler resolves it.

#### 3.1.5 A placeholder that is a whole operand reads a value

A `{name}` placeholder is read in one of two ways, decided by where
it stands:

- **A whole operand reads the value.** When the placeholder is the
  entire operand, it reads the value its name is bound to, with its
  type, exactly as the bare name does (§3.1.4). The operands are a
  whole source (`x in {name}`), a whole list element (`[{name}]`,
  `[{name}…]`), a whole operand of an expression in a source — a
  named generator's or a set operator's argument (`fib({n})`,
  `take(xs, {n})`), a range's bound or step (`0..{n}`, `{a}..{b}`), a
  list element's expression (`[{n} + 1]`), a source that is one
  expression (`{i} + 1`) — and a whole operand of a predicate's
  expression, such as a call argument (`regex_match({size}, "^1m$")`,
  §10.9.1). A `str` bound to `30m` is the string `30m` in each; it is
  not written into the source and read back as the number 0.03.

  In a source and in a predicate's expression the operand is bound to
  its value and never written into the text
  (`kernel::interp::bind_operands`, `dsl::compile::eval_bound_expr_for`).
  So every value reaches a generator, a range or a call as itself,
  including those no literal of the language spells: `where
  f64_add({x}, 0.5) > 2` adds to an infinity, a NaN or `-0.0` as it
  is, whether `x` is an `f64` or an `f32` (read as the `f64` holding
  its number, §9.6), and a string holding quotes, braces or commas, an
  `i64`, a `bool`, JSON, a vector, a `vec_str` and bytes each arrive
  unchanged: `fib({b})` over a `bool` is refused naming the `bool`,
  `{i}..2` over the `i64` `-3` is −3 through 1, and `{f}..2.0` over an
  infinity is refused naming it.

  How an operand stands in its expression's program depends on who
  evaluates it. A program that evaluates a source or a predicate while
  it runs — a `fold`, a producer, a `for` statement when its traversal
  opens, a tile's `@for` when it renders — builds the expression's
  program once, each operand an input of the value's type, a wire as a
  binding reads it: an operand that moves from cycle to cycle
  (`vec_tail(vals, 3 + cycle % 2)` reads `cycle`), or from tuple to
  tuple (`where {i} % 3 == 0` reads each tuple's `i`), writes its value
  into that program and pulls, and builds nothing. Two operands are the literals of their
  values instead, read from the expression and the nodes' signatures,
  since a literal and a wire differ there: one a constant parameter of
  a node reads, inside its argument (`regex_match(s, {pattern})`,
  `clamp(x, {lo}, 10.0)`, every parameter the node reference lists as a
  constant), which only a value known when the program is built may
  fill, and a `u64` negated where it stands (`-{n}`), which is the
  `i64` its literal writes where the negation of a `u64` wire is
  refused. Those build a program per value, kept as any other. An
  operand is otherwise typed as the wire it is: `fib({n} + -1)` over a
  `u64` is refused as `n + -1` is in a binding. A host's evaluation
  (`evaluate_spec`, `eval_const_expr` and the evaluators of
  `iteration::comprehension::runtime`) and the build's evaluation of a
  source over constants (§10.7.0) write every `u64`, `f64` and string
  operand as its literal, so they compute and refuse what the build
  computes and refuses. Any other value, and a string holding a brace
  anywhere but a constant parameter, is an input in either; a constant
  parameter refuses such a value as it refuses any value not known when
  the program is built. §10.7.0 says when each refusal is raised.

  A source keeps the kernels its expressions are evaluated in across
  its evaluations, as a predicate does across its tuples
  (`dsl::compile::BoundKernels`): a source that depends on an earlier
  axis is evaluated once per tuple of the axes before it, and a fold's
  sources across every evaluation of the fold, and each evaluation
  writes its operands into the kernel it built the first time and
  pulls. A predicate a program evaluates keeps its kernels across every
  evaluation of its comprehension too, held by the fold's program, the
  `for` statement's traversal or the tile's projection
  (`iteration::comprehension::runtime::PredicateKernels`). An operand that is a whole
  argument or bound, `fib({n})` and `0..{n}`, is its value with no
  expression built, and an expression whose operands are all literals
  is folded once.

  A fold's program also reads each source's text once, when it is
  built, into the form the reading above takes for it on every
  evaluation (`iteration::comprehension::eval::ResolvedSource`): a name,
  bare or a whole placeholder of a plain name; a projection, bare or a
  whole placeholder of a member path (`{rec.xs}`); a range, with its
  bounds' and step's expressions; a named generator, with its
  arguments' expressions; any other expression, with the bare names it
  reads; and each of these with its placeholders that are whole
  operands of names (`vec_tail(vals, {n})`, `0..{n}`, `fib({n})`), the
  form of the text with each written as the bare name it reads, so it
  costs what the bare text costs. A placeholder whose bare name would
  read otherwise (`{inf}`, a callee's place) keeps the reading above.
  An evaluation runs from
  the form: it reads the names, writes each expression's operands and
  pulls, and holds a list it reads whole by the list. A text with a
  placeholder that substitutes text (`pre_{size}`) or composes a name
  (`{t_{n}}`), whose form can change with the value, a quoted string, a
  list, the cursor form, a set operator, a sequencer and a partition
  call keep the reading above. The
  form makes the reading's choice on every input: where the reading
  would answer anything but values (a read of None, a refusal), the
  reading itself evaluates the source, so what it reports is unchanged,
  and a build with debug assertions evaluates every source both ways and
  holds them equal.

  The names a source reads are known when the program is built
  (`Source::names_read`), and a placeholder changes none of them: a
  whole operand of a name reads that name, and the names beside it in
  the expression are read as they are without it, so
  `vec_tail(vals, {n})` reads `vals` and `n` as `vec_tail(vals, n)`
  does, and a bare name after a range's `..` inside a slice
  (`vals[lo..hi]`) is a name of its own. A composed name reads its
  leaves, and every name of the scope it can spell is read too (a
  `fold`'s, a producer's, a `for` statement's and a tile's alike, and a
  `for` body's and a scope module's from the scope around them), since
  the name it composes is known only when the leaves are bound. A name
  read that nothing binds is refused at build (§5 V3), beside a
  placeholder as alone.
- **Anything else substitutes text.** A placeholder that is part of a
  larger token (`pre_{size}`, `{a}.{b}`, `{n}k`; a path's dot joins
  across whitespace, as the language reads `xs . n` as `xs.n`, so
  `{n}` in `xs. {n}` is in a member's place as in `xs.{n}`, and no
  operand) or inside a quoted
  string (`'table_{region}'`, `"a_{x}, b_{x}"`) writes the value's
  text into the source, which is then read.

A **composed name** (`{load_timeout_{size}}`) composes its text from
its leaves, which is text substitution, and the composed name is then
read as a reference. It is the only way to write a reference whose
name is computed, since a bare name has no composed form, and it
keeps the value's type like any other whole operand. A `for` statement
takes one too: when its traversal opens, every wire of the enclosing
scope that the composition can spell is captured with the names the
comprehension reads outright (for_traversal.md §3.1).

Whole operands (a generator's argument, a range's bound, a list
element and its expression, a source that is one expression, a whole
source), text substitution inside quotes, an escaped brace, and a
composed name:

```polydat compile
input cycle: u64
extern n: u64 = 4
extern size: str = "30m"
extern region: str = "us"
extern x: str = "q"
extern k_values: vec_u64 = "[1, 2]"
extern k_1_limits: vec_u64 = "[10, 20]"
extern k_2_limits: vec_u64 = "[30]"
for a in fib({n}), b in 0..{n}, c in [{n} + 1], d in [{n}], i in 1..3, e in {i} + 1, s in {size} {
    y := u64_add(a, b)
}
for t in 'table_{region}', u in "a_{x}, b_{x}", v in 'a_\{b\}' {
    z := hash(cycle)
}
for k in k_values, limit in {k_{k}_limits} {
    w := u64_add(k, limit)
}
```

So `x in {name}` and `x in name` are the same source, `[{name}]`
and `[name]` the same list, and `0..{name}` and `0..name` the same
range. A source value is peeled or wrapped by
`iteration_interior` (§3.1.2) either way, so a string still yields its
tokens as a source and stays whole as a list element. A value that
holds source syntax is not expanded: with `spec` bound to the string
`0..10`, `x in {spec}` yields the one token `0..10`, as `x in spec`
does. A source computed from a value is written with the placeholder
as part of the source (`x in fib({n})`), not as all of it.

A whole operand whose body is not a name, such as a format
specifier, and one whose name nothing binds, are read by the text
rule, so an unbound name is refused as an unresolved placeholder
(§5 V3). Synthesis-time pre-evaluation
(`pre_evaluate_clause`) reads a whole source and each element of a
bracketed list by the same rules, this one and §3.1.4's, against the
prior elements' probes, the parent kernel and the workload params in
that order, so the type it infers for an element is the type the run
time binds.

### 3.2 `cartesian(c1, c2, ..., cN)` — dependent product combinator

```text
cartesian(
    clause(k, 1..10),
    clause(profile, {profiles}),
)
```

Sequential composition of N children, evaluated **left-to-right**
with each child's source evaluated in a context that binds the
prior children's names. The classical independent cross-
product is the **degenerate case** when no child's source
references a prior child's variable.

- Children must have **disjoint name sets**. (If `clause(k, ...)`
  and `clause(k, ...)` both appear under one `cartesian`, the
  parser rejects with a duplicate-name error — there's no
  meaningful interpretation.)
- **Dependent sources are allowed**: clause N's source
  expression may reference clause M's variable for M < N
  (e.g. `cartesian(clause(outer, [a,b,c]), clause(inner, pre_{outer}))`).
  Evaluation is left-to-right dependent enumeration —
  mathematically a dependent product (Σ in type theory), not
  the free cross-product (Π). The classical Π semantics emerge
  automatically when children's sources contain no
  cross-references.

An independent and a dependent product in the text form, each clause
after a comma:

```polydat compile
input cycle: u64
extern profiles: str = "small, large"
for k in 1..10, profile in {profiles} {
    x := hash(k)
}
for outer in 1..4, inner in 0..{outer} {
    y := u64_add(outer, inner)
}
```

The text form writes no cartesian that repeats a name: a repeated name
starts another member of an inferred union (§8.4), so the shapes differ
and V2 refuses it:

```text
for k in 1..4, j in 1..3, k in 5..8 { … }   # V2: tuple shape (k) does not match (k, j)
```

**Tuple shape:** disjoint union of children's tuple shapes, in
declaration order.

**Cardinality:** depends on whether any child references prior
children's variables:

- **Independent** (no cross-references): cardinality is the
  classical **product** of children's cardinalities
  (`bounded × bounded = bounded`; `bounded × unbounded = unbounded`;
  etc.). This is the special case the static IR interpreter can
  optimize via cached per-child enumeration.
- **Dependent** (any cross-reference): cardinality is a
  **dependent sum** — for each outer-clause value, the inner-
  clause cardinality may differ. The total cardinality is
  `Σ_{outer ∈ C_outer} |C_inner(outer)|`. Reduces to the
  product when `|C_inner(outer)|` is constant. The sum is known
  only when the comprehension is evaluated, so the metadata reports
  a bound on it or reports it unknown, never an exact count (§6.1).

**Independence detection** is a compile-time pass: examine each
child's source for `{name}` references to any prior child's
name. The pass produces an `is_dependent` flag the interpreter
and the optimizer consult.

**Rationale for dependent semantics by default.** The algebra's
general operator is the dependent product, and the independent
cross-product is its special case, treated as an optimization.
Authors therefore write the same flat clause shape whether or not
their clauses reference each other, and the independence pass
selects the enumeration.

### 3.3 `zip(c1, c2, ..., cN, mode)` — lockstep combinator

```text
zip([
    clause(x, 1..10),
    clause(y, 11..20),
], mode = Strict)
```

Produces the diagonal of the cartesian — tuple K binds each
child's K-th value. Strict mode errors on length mismatch;
`Truncate` truncates to the shortest; `Cycle` cycles shorter to
longest.

A program's Strict zip whose children's lengths are all known when
the program is built, and differ, is refused then (V7, §5), in every
form that writes a comprehension (a `for` statement, a producer, a
`fold`, a tile's `@for`): a child's length is known when its
cardinality is `Bounded`, as a literal list's, a range's over
constants and a source's the build evaluates (§10.7.0) are, and the
refusal names each child by the names it binds, with its length. What
the build can know, it refuses at build; a zip with a child whose
length only the run knows is checked when it runs, as below.

The Strict error is `RuntimeError::ZipLengthMismatch`, naming each
child's length, on every path. A traversal reports it when it opens.
A streaming surface yields tuples while every child has a value and
reports the error when one child ends before another, so the tuples
before the mismatch stay delivered; a consumer that stops early never
sees it. A Strict zip whose addressable children differ in length is
not index-addressable, so an enclosing order, cartesian, or cycle zip
pulls it and meets the error rather than reading positions only up to
the shortest child.

- Children must have **disjoint name sets** (same as cartesian).
- A child's count may be unknown when the program is built, in every
  mode: a source over a wire (`({ticks}, 1..10)`, `(p.stable,
  p.center, [6, 12])`), a placeholder, or a range or generator that
  reads a name is a list once the traversal opens, and the zip counts it
  then, so `Strict` checks the lengths and `Truncate` takes the shortest
  when it opens, as the runtime evaluates every child before it pairs
  them. Its cardinality is `Unbounded` until then, which a non-`Lex`
  order over the zip still refuses (V6). The operand plan below says how
  a `Cycle` child of unknown count is held.

**Empty operands.** Every tuple of a zip binds every name of every
child, so an empty child leaves no value to bind. Under `Truncate`
the shortest length is 0 and the zip is empty. Under `Strict` an
empty child is a length mismatch unless every child is empty, in
which case the zip is empty. Under `Cycle` an empty child empties
the whole zip, because an empty child has no value to cycle: the
zip of `1..10` and an empty list under `Cycle` has no tuples, not nine
tuples that omit the second name. (That tree is built through the
algebra; the text grammar has no form for an empty literal list in a
zip, and a `for` statement written that way is refused.) The rule holds on every path, the traversal,
the streaming surfaces, and the metadata cardinality (`Bounded(0)`),
and it covers a child that is empty only once it is evaluated, such
as a filter that keeps nothing.

**Cycle operand plan.** A cycle zip re-emits a shorter child's
earlier tuples once that child runs out, and how it does so depends
on each child's metadata (§10.7). A child with an index function
(an **indexed** operand) is read at `i mod |child|` and holds
nothing. Of the remaining children, one **streams**: the first
whose count is unknown, or, when every count is known, the one with
the largest bound. The streamed child is pulled once per tuple and
rewound when it runs out before the zip does. Every other child is
**buffered**: drained once and replayed. The zip's working set is
the sum of the buffered children's bounds; it is unbounded if a
buffered child has no bound, and zero (the zip streams) if no child
is buffered. In `zip_cycle({ticks}, 1..1000, ["a", "b", "c"])` the range and
the list are indexed, the unknown-count `{ticks}` streams, and nothing
is buffered.

The three modes in the text form, the last the operand plan's example:

```polydat compile
input cycle: u64
extern ticks: vec_u64 = "[1, 2, 3, 4]"
for (x, y) in (1..10, 11..20) {
    a := u64_add(x, y)
}
for (x, y) in zip_truncate(1..10, 11..30) {
    b := u64_add(x, y)
}
for (t, x, c) in zip_cycle({ticks}, 1..1000, ["a", "b", "c"]) {
    d := u64_add(t, x)
}
```

The zips refused when they compile, a Strict mismatch the build can
count among them, and a Strict mismatch found where the shorter child
ends (by a traversal when it opens over a wire whose count the build
does not know, and by a fold over one when it is read):

```text
for (x, x) in (1..3, 1..3) { … }                    # V1: `zip` binds the name `x` more than once
for (x, y) in (0.0..1.0, 1..3) { … }                # V7: zip in Strict mode: zip children must all be discrete; a continuous source was found
s := fold(for (x, y) in (1..4, 1..5), add3, 0)      # V7: zip in Strict mode: its children differ in length (`x`: 3, `y`: 4), and a strict zip pairs them by position to the end of each; `zip_truncate` pairs them to the shortest, and `zip_cycle` repeats the shorter
for (t, x) in ({ticks}, 1..10) { … }                # builds; the traversal fails when it opens: zip strict: child lengths differ ([4, 9])
l := [cycle, 2, 3]
w := sum_of(for (a, b) in (l, [4, 5]), map: f)      # builds; reading `w` fails: fold at …: the source failed: zip strict: child lengths differ ([3, 2])
```

Zips over wires, the members of a record among them, and a list
literal beside them, folded per cycle (§9.5.5):

```polydat compile
input cycle: u64
extern ticks: vec_u64 = "[1, 2, 3, 4]"
extern xs: vec_f64 = "[1.0, 1.5, 0.5, 1.0, 1.25, 0.75]"
weighted(t: u64, k: u64) -> (y: f64) := {
    y := to_f64(t * k)
}
scaled(s: bool, c: f64, k: u64) -> (y: f64) := {
    y := if(s, c * k, 0.0)
}
p := stability_profile(xs, [2, 4, 6], min_samples: 2)
w := sum_of(for (t, k) in (ticks, [4, 3, 2, 1]), map: weighted)
q := sum_of(for (s, c, k) in (p.stable, p.center, [2, 4, 6]), map: scaled)
r := sum_of(for (t, k) in zip_truncate(ticks, 1..100), map: weighted)
```

**Tuple shape:** disjoint union of children's tuple shapes.
**Cardinality:** `min`, `min`, or `max` of children's
cardinalities respectively per mode, and 0 under every mode when a
child is empty.

### 3.4 `union(c1, c2, ..., cN)` — concatenation combinator

```text
union(
    cartesian(clause(k, 10), clause(limit, 10..20)),
    cartesian(clause(k, 100), clause(limit, 100..200)),
)
```

Produces the concatenation of children's dispense streams in
declaration order.

- Children must have the **same tuple shape** (same set of names,
  in the same order). A consumer pulling from a union always
  receives a tuple with one consistent shape, so downstream
  consumers can destructure by name without knowing which
  sub-space the tuple came from.
- Children's tuple-name set order is checked structurally; if
  child A produces `(k, limit)` and child B produces
  `(limit, k)`, the parser rejects (despite the same name set).

**Tuple shape:** equal to (and inherited from) any child's tuple
shape.
**Cardinality:** sum of children's cardinalities. Unbounded if
any child is unbounded; if a child appearing before another is
unbounded, the later children are unreachable (compile warning).

The bracketed union of the text form, one member per line:

```polydat compile
input cycle: u64
for [
    for k in 10, limit in 10..20,
    for k in 100, limit in 100..200,
] {
    y := u64_add(k, limit)
}
```

```text
for [ for k in 10, limit in 10..20, for limit in 100..200, k in 100 ] { … }   # V2: tuple shape (limit, k) does not match (k, limit)
for [ for k in 10, limit in 10..20, for j in 100, limit in 100..200 ] { … }   # V2: tuple shape (j, limit) does not match (k, limit)
```

### 3.5 `filter(c, predicate)` — selection modifier

```text
filter(
    cartesian(clause(k, 1..10), clause(limit, 1..10)),
    "{k} * {limit} <= 50",
)
```

Produces the substream of tuples for which `predicate` evaluates
to `true`. Tuples that evaluate to `false` are dropped; tuples
where the predicate fails to evaluate (missing name, type error,
etc.) are runtime errors.

- Predicate is a Polydat boolean expression; names referenced must be
  in the comprehension's tuple shape or inherited from the
  enclosing parent scope.
- Predicate evaluates **per-tuple**, not per-batch — `filter` is
  inherently streaming.

The text form writes the predicate after `where`:

```polydat compile
input cycle: u64
for k in 1..10, limit in 1..10 where {k} * {limit} <= 50 {
    y := u64_add(k, limit)
}
```

**Tuple shape:** equal to the input comprehension's tuple shape.
**Cardinality:** `BoundedAtMost(N)` if input was `Bounded(N)`;
`Unbounded` if input was `Unbounded`. Actual count is a runtime
fact dependent on predicate evaluation against actual values.

### 3.6 `order(c, strategy, truncation?, seed?)` — permutation modifier

```text
order(
    cartesian(clause(k, 1..10), clause(limit, 1..10)),
    Halton, truncation = Some(20),
)
```

Produces a permutation of the input stream. Optionally truncates
to the first N tuples in the new order. `seed` is the authored seed a
seeded strategy (`Shuffle`, `Lhs`) derives its state from, together
with the input's structural identity (§9.6); absent, the strategy's
fixed default applies. A seed on any other strategy is rejected at
parse. Each named strategy is a
stable, decidable permutation rule whose closed-form description
is known to the optimizer (§10). User-supplied `Custom(fn)`
orderings are deliberately excluded — they cannot be analyzed for
push-down and would force the input to materialize in full at
every use site. If a workload need cannot be expressed by the
named strategies, the spec is the right place to add a named
strategy, not a user-callback escape hatch.

The strategy taxonomy is the closed `StrategyName` set (§14.4):
`Lex`, `ReverseLex`, `Diagonal`, `Antidiagonal`, `Extrema`, `Shells`,
`Halton`, `Sobol`, `Lhs`, and `Shuffle`. An input's `IndexFn` is its
**addressing scheme**: a closed-form mapping from a position
`0..cardinality` to the tuple at that position, or `None` when no
such mapping exists (§10.7 defines the variants). Each strategy
declares its **input requirement** in terms of the input's
`IndexFn` and its
behavior over discrete vs. Continuous inputs. The validator
(V4) accepts only inputs whose `IndexFn` satisfies the
strategy's requirement; V8 additionally requires Continuous
inputs to be wrapped in a strategy that supports them.

**Strategy invocation surface.** A strategy is invoked through
`Strategy::select(index_fn, cardinality, truncation, seed) ->
Selection`. It reads only the input's shape, its `IndexFn` and
tuple count, and returns the positions it emits, in emission order,
cut to the truncation. A `Selection` is a prefix `0..n`, a reversal
held as its bounds, or a list of chosen positions, so a caller that
can compute the tuple at a position computes only the selected
ones. `apply(input, truncation)` is that selection looked up against
an `EvaluatedInput { tuples, cardinality, index_fn }` that already
holds its tuples (each source's own `EvaluatedSource` is §10.7.6).
A zip and a union are one axis for every strategy that takes them: the
strategy selects positions `0..|input|` of the zip's or union's own
enumeration. The geometric strategies (`extrema`, `shells`,
`diagonal`, `antidiagonal`) take a zip as a degenerate one-axis input
and refuse a union, whose segments are no one lattice (V4, the table
below).

**An order's output is index-addressable.** Its selection is a list of
positions into its input, so position `i` of the output is the input's
tuple at the `i`-th selected position. An order's `IndexFn` is therefore
a one-axis `Lattice` as long as its selection, sized by the order's
cardinality (its bound when the count is at most one), and every
strategy accepts it (§7.4 O2). The two `Lex` cases differ: an
untruncated `Lex` passes its input's `IndexFn` through (I5), and a
truncated `Lex` selects a prefix of an addressable input's positions,
while over an input with no `IndexFn` (a filter's output, a dependent
cartesian) it counts tuples as they stream and has none. An order over a
continuous space addresses the tuples it sampled the same way, as does a
non-`Lex` order over a filter, whose selection is positions into the
filter's input (V5). An order over an order holds only its own
selection over the inner one, so its working set is that selection, not
the inner order's tuples (§6.2).

Because the shape is *always* known by the time
`select` runs, V4 is enforceable at strategy-invocation time
however the source was authored (literal, range, context-free
generator, or workload-param).

| Strategy | Input requirement | Discrete behavior | Continuous behavior |
|---|---|---|---|
| `Lex` | any (incl. `None`) | Natural enumeration order — pass-through (§10.2 R1) | Rejected — Continuous has no natural enumeration; use a sampling strategy |
| `ReverseLex` | any non-`None` discrete | Reverse the input's index range | Rejected — same reason |
| `Shuffle` | any non-`None` | Random permutation of the input's index range (PRNG seed captured at materialization) | n PRNG draws from the measure, returned in shuffle order |
| `Halton` | any non-`None` | K-D Halton over Lattice; 1-D Halton sequence over Lockstep / Modular / Concatenation. `n` distinct tuples in the order the sequence first visits them, and untruncated a permutation of the input (below) | **Native** — K-D Halton over `[0,1)^K` mapped to the input's interval(s); the canonical use case |
| `Sobol` | any non-`None` | K-D Sobol over Lattice; 1-D Sobol over single-axis index spaces. Distinct tuples and an untruncated permutation, as `Halton` | **Native** — same shape as Halton, Sobol generator |
| `Lhs` | any non-`None` | K-D Latin hypercube over Lattice: `n` distinct tuples with each axis's values used evenly, and untruncated a permutation of the lattice (below); uniform random over single-axis index spaces (degenerate) | **Native** — K-D Latin Hypercube over `[0,1)^K` mapped to the input's interval(s) |
| `Extrema` | any non-`None` but a union's | The lattice index space stratified by interior count, corners first (stratum 0 the 2^N corners, 1 the edges, 2 the faces, …); `/k` keeps the first k complete strata, never part of one, so `extrema/1` is every corner. {first, last} over 1-D (degenerate) | K-D box corners over a Continuous Lattice (interval endpoints on each axis); 2K extrema for K-D |
| `Shells` | any non-`None` discrete but a union's | Concentric shells around lattice center, outermost first: a shell is the points at one L∞ distance from the center, and within a shell the order is lexicographic. That is the strategy's one origin, `outer`; the text form refuses any other (`shells(origin=center)` is a parse error). Concentric pairs over 1-D (degenerate) | Rejected — "shells" in continuous space is ill-defined without a discretization parameter |
| `Diagonal` / `Antidiagonal` | any non-`None` discrete but a union's | Diagonal walk over Lattice with N≥2 axes; trivial over 1-D (degenerate) | Rejected — continuous diagonal would emit uncountably many points; no canonical "step" |

Strategies marked "Native" for Continuous (Halton, Sobol, Lhs)
are the canonical sampling strategies for continuous parameter
sweeps — these are precisely the low-discrepancy quasi-random
sequences whose mathematical definition lives in continuous
space, and discretization is the special case. Workloads that
sample real-valued ranges should default to one of these three.

Every strategy in the text form, in the terse `name/N`, bare, and
keyword spellings, with a seed for the seeded strategies and the
`space_filling` meta-form:

```polydat compile
input cycle: u64
for k in 1..10, limit in 1..10 order lex/4 {
    a := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order reverse_lex {
    b := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order diagonal/5 {
    c := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order antidiagonal/5 {
    d := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order extrema(strata=2) {
    e := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order shells(origin=outer, depth=3) {
    f := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order halton/20 {
    g := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order sobol/20 {
    h := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order lhs(count=20, seed=7) {
    i := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order shuffle(seed=3) {
    j := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order space_filling(sobol, count=8) {
    m := u64_add(k, limit)
}
```

The order specifications the parser refuses, and the inputs V4 refuses
(§5):

```text
for k in 1..10, limit in 1..10 order shells(origin=center) { … }              # order shells: unknown origin 'center' — the only origin is outer, the shells around the lattice center from the outermost inward
for k in 1..10, limit in 1..10 order halton(seed=3) { … }                     # order halton: takes no seed; a seed applies to shuffle and lhs
for k in 1..10, limit in 1..10 order space_filling(halton, seed=3) { … }      # order space_filling: takes no seed; a seed applies to shuffle and lhs
for k in 1..10, limit in 1..10 order zigzag { … }                             # order spec: unknown strategy 'zigzag' — expected one of lex/reverse_lex/diagonal/antidiagonal/extrema/shells/halton/sobol/lhs/shuffle, or space_filling(halton|sobol|lhs, …). The set is closed: no form names a function of your own.
for k in 1..10, limit in 1..10 order halton(count=3, count=4) { … }           # order halton: 'count' is given more than once; give each argument once
for k in 1..10, limit in 1..10 order halton(depth=3) { … }                    # order halton: takes no 'depth' argument; it takes count
for k in 1..10, limit in 1..10 order halton(count=x) { … }                    # order halton: count takes a whole number, got 'x'
for x in 0.0..1.0 order reverse_lex/3 { … }                                   # V4: strategy `ReverseLex` cannot take this input: reverse_lex does not accept continuous input
for x in 0.0..1.0, y in 0.0..1.0 order shells/3 { … }                         # V4: strategy `Shells` cannot take this input: shells does not accept continuous input
for [ for k in 10, limit in 1..=5, for k in 100, limit in 1..=5 ] order extrema/1 { … }   # V4: strategy `Extrema` cannot take this input: extrema requires a cartesian input; got union
```

**`Lhs` over a lattice never repeats a tuple.** `lhs/n` draws `n`
distinct tuples, or every tuple when the lattice has fewer, and uses
each axis's values evenly: an axis with at least `n` values
contributes `n` different ones, one from each of `n` equal strata of
its range, and a shorter axis of `s` values uses each of them
`⌊n/s⌋` or `⌈n/s⌉` times. Untruncated, `n` is the lattice's size, so
every tuple is drawn exactly once and the order is a seeded
permutation of its input, which is what N2 (§7.5) relies on. Where
some axis has at least `n` values that axis alone keeps the samples
apart, and each axis draws its strata independently. Where every
axis is shorter than `n`, independent draws would repeat tuples, so
the samples are the first `n` points of a balanced enumeration of
the lattice (a bijection onto it every prefix of which uses each
axis's values evenly), with each axis's values relabelled and the
points emitted in an order, both drawn from the seed
(`strategies::lhs`).

**`Halton` and `Sobol` over a discrete input never repeat a tuple.**
Each point of the sequence falls in one cell of the input's lattice
(one position, over a zip or a union), and the sequence comes back to
cells it has visited before it has visited them all. The order is the
tuples in the order the sequence **first visits** them, a point that
lands on a visited tuple being skipped: `halton/n` is `n` distinct
tuples, or every tuple when the input has fewer, and the untruncated
order is every tuple exactly once, a permutation of its input, which
is what N2 (§7.5) relies on. The walk along the sequence is bounded
by the count asked for, at `max(8·n, 256)` points, so that a truncated
order costs its count whatever the size of the input
([for_traversal.md](for_traversal.md) §5.2). Tuples the sequence has
not reached within that walk follow in ascending position. That
happens only where the count is close to the input's size and the
sequence fills the lattice unevenly, which is seen from five axes up
(one tuple of the 243 of five three-valued axes under `sobol`, two of
the 2048 of eleven two-valued axes under `halton`); every lattice of
up to three axes that the tests cover is ordered by the sequence
alone (`strategies::first_visits`). Over a continuous or hybrid input
the order samples: each of the sequence's first `n` points is a draw,
and there is no tuple to repeat.

**A selection that cannot be held is an error.** A strategy holds the
positions it selects; one this machine cannot hold, such as an
untruncated `halton`, `lhs` or `diagonal` over a product of 10^10
tuples, is refused when the order opens with `RuntimeError::OrderEval`
naming the order and the count (`order halton: a buffer of 10000000000
elements cannot be allocated on this machine`), on every surface, never
a panic or an abort. `extrema/k` counts its strata in closed form and
walks only the ones it keeps, and `shells/n` walks its shells from the
outermost in and stops at `n`, so `extrema/1` over that product costs
its corners and `shells/4` its four positions; strata or positions
that cannot be held are refused before any is walked. Position
arithmetic does not overflow: `lhs` takes a stratum's first value
`⌊stratum · size / n⌋` in 128 bits.

**Degenerate compositions are not errors.** A strategy applied
to an input that mathematically satisfies its requirement but
collapses to a trivial form (e.g. `Extrema` over a 1-D index
space yielding `{first, last}`) is well-formed and compiles. The
validator does **not reject mathematically valid recipes**, because
automated workload generation, exploratory testing, and
parameter-sweep tooling often produce technically-degenerate
forms that are nonetheless correct. §5.8 specifies the validation
modes that report these as warnings (default) or errors (strict
mode).

- Strategies split into **streaming** (`Lex` only) and
  **materializing** (every other strategy). See §6.
- Per-strategy validity constraints — see V4 in §5.

**Tuple shape:** equal to the input comprehension's tuple shape.
**Cardinality:** equal to input cardinality if `truncation` is
`None`; `min(input, truncation)` otherwise.

---

## 4. Closure and identity axioms

### 4.1 Closure

**Axiom C1 (uniform return type).** Every constructor returns a
`comprehension`. Every constructor accepts only `comprehension`s
(plus the constructor-specific scalar parameters: predicate
string, strategy, truncation, zip mode, source expr). There is
no auxiliary value type the user can mistakenly substitute.

**Axiom C2 (compositional well-formedness).** A comprehension is
well-formed iff every node in its AST passes its constructor-
specific shape check (§3) against its children's
**already-well-formed** shapes. Well-formedness is decidable in
one bottom-up pass over the AST.

### 4.2 Identity

**Axiom I1 (singleton union is identity).** `union(c)` ≡ `c`.

**Axiom I2 (singleton cartesian is identity).** `cartesian(c)`
≡ `c`. (A one-child cartesian is just the child.)

**Axiom I3 (singleton zip is identity).** `zip([c], _mode)` ≡
`c`. The mode is irrelevant when there's one input — nothing to
synchronize against.

**Axiom I4 (trivially-true filter is identity).** `filter(c,
"true")` ≡ `c`. The parser MAY fold this away; the runtime MUST
behave identically.

**Axiom I5 (lex order with no truncation is identity).**
`order(c, Lex, None)` ≡ `c`. (`Lex` IS the default emission
order; un-truncated reorder produces the original stream.)

These five identities make the AST canonicalizable: any well-
formed AST has a unique normal form under repeated identity
elimination.

The three the text form can write, a one-member union (I1), a `where
true` (I4) and an untruncated `order lex` (I5), each traversing what
`for k in 1..4` does; the text has no one-clause zip (`(k) in (1..4)`
is refused, a tuple clause binding two names or more), and a
one-clause cartesian is the clause:

```polydat compile
input cycle: u64
for [
    for k in 1..4,
] {
    a := hash(k)
}
for k in 1..4 where true {
    b := hash(k)
}
for k in 1..4 order lex {
    c := hash(k)
}
```

---

## 5. Validity axioms

Not every syntactically-composable AST is semantically valid.
The validity rules are **type-level constraints** the well-
formedness check (Axiom C2) enforces. There are nine of them
(V1 – V9). Every one is refused unconditionally, on every surface and
under every pragma.

**Axiom V1 (cartesian / zip disjoint names).** All children of
a `cartesian` or `zip` must have disjoint tuple name sets.
*Reason:* a merged tuple with two values for the same key is
ambiguous; the algebra refuses to define which wins.

**Axiom V2 (union shape uniformity).** All children of a
`union` must have **identical** tuple shapes — same names, same
declaration order. *Reason:* downstream consumers destructure
union output by name; allowing variable shapes would break the
consumer's ability to write one expression that handles all
sub-spaces.

**Axiom V3 (name closure).** Every name a clause source or a filter
predicate reads is bound by the comprehension where it is read, or
supplied by the surface the comprehension is evaluated on. *Reason:* a
name neither bound nor supplied has no value. Reading it as None would
give the comprehension a meaning, a source that yields nothing or a
predicate that keeps nothing, but not the one its author wrote, and
the program would run with a silently wrong answer; so V3 is refused
as the other axioms are, `pragma strict` or not. This holds for every
place a comprehension reads a name: a predicate's `{name}` and its bare
words, a range bound (`0..zz`, `0..{zz}`), a generator's argument
(`pow2({zz})`), a whole source (`k in zz`), and a list element.

What the comprehension binds where a name is read:

- A clause's source reads with the names of the clauses before it in
  every enclosing `cartesian` bound, the dependent product of §3.2. A
  `zip`'s and a `union`'s operands bind nothing for each other.
- A filter's predicate reads each tuple of its input, so its `{name}`
  elements are bound by the names that input binds. A bare word in a
  predicate is a name (§10.9.1) that nothing binds or supplies: a
  predicate reads its scope only through `{name}`.

The names a source reads are the names its evaluation reads
(`Source::names_read`), which differ from the text of two forms:

- **A composed name** `{k_{k}_limits}` reads its leaves, here `k`, and
  then the name they compose to, here `k_1_limits` when `k` is 1. The
  composed name is known only once its leaves are bound, so V3 at
  compile checks the leaves, and the composed name is read when the
  source is evaluated, under the rule below. `k in {k_values}, limit in
  {k_{k}_limits}` and `k in k_values, limit in {k_{k}_limits}` read
  `k_values` and `k`, which the first clause binds for the second.
- **The cursor form** `all(<cursor>)` reads the cursor's extent, the
  outputs `__cursor_extent_<cursor>_start` and `_end` that a `cursor`
  declaration compiles to, not a value named after the cursor. A scope
  that declares the cursor supplies its extent; the V3 diagnostic names
  a missing one as the extent of the cursor.

A `for` statement's source accepts neither form; both are comprehension
text that a host evaluates against a scope (`evaluate_for_iteration`).

What each surface supplies (§9.5):

- A coordinate stream and a scoped-kernel stream supply no name.
- A `for` traversal supplies the names of the scope it opens in, which
  it captures when it opens ([The `for` Construct](for_traversal.md)
  §5.2).

V3 is checked on the tree as written when the surface compiles it
(`validate::unresolved_names`, with the surface's `Surface`, lists each
name bound nowhere and where it is read, a clause's source or a
predicate). The `for` lowering checks every traversal and every producer
binding against the names of the scope its statement is written in, a
module body's producer bindings against the module's inputs and
bindings, and the stream compile (`CompiledComprehension::from_ast`)
checks against no name.

A name bound nowhere is refused, under every pragma and in either
validation mode, with `ValidationError::V3UnresolvedNames`
(`validate::check_names`, and `check_names_in` where the surface has a
scope whose names it can list). The refusal is one text wherever the
comprehension is written, a `for` statement, a producer binding, a
`fold`'s source, a tile's `@for` and a module body's producer: it names
the statement and where it is, each such name and where it is read, and
the nearest name the comprehension binds or the scope has, within a
third of the name's length in single-character edits, written as the
place it is read reads a name (`{limit}` in a predicate, `limit` in a
source). A bare word in a predicate is refused the same way, and the
refusal shows how a string is quoted.

What the compile cannot know is read at run time, and a name read then
that is bound nowhere reads None, which propagates
([None Semantics](none_semantics.md) Rule 1), identically on every
surface and every engine:

- A composed name `{k_{k}_limits}` is checked by its leaves at compile;
  the name they compose to is read when the source is evaluated, and a
  composition nothing binds yields nothing for the tuples that compose
  it, because no compile can know it. A host that evaluates
  comprehension text against a scope of its own
  (`evaluate_for_iteration`) compiles nothing and reads every name this
  way.
- A clause source that reads None yields nothing, so every cartesian it
  takes part in yields nothing. The decision comes out of the
  evaluation: a source yields nothing when a name it reads after
  composition, a composed name, a placeholder, a bare reference, a list
  element, a call argument, or a cursor's extent, is bound nowhere or
  bound to None, and every other failure of the evaluation is the
  comprehension's error (`RuntimeError::SourceEval`).
- The traversal evaluators report each such read per clause
  (`evaluate_for_iteration_with_none_reads`, which returns a `NoneReads`
  beside the `EvaluatedIteration`, indexed like its `clauses`): the
  name as read with whether it was unbound (`NoneRead::Unbound`) or
  bound to None (`NoneRead::BoundNone`), once each over all the
  clause's evaluations. A host that holds a read of an unbound name as
  an error reads it there; polydat's own evaluation yields nothing.
- A predicate that reads None for a tuple is None and keeps no tuple
  (§10.9.1). `&&` and `||` stop at the first operand that decides them,
  so a tuple a predicate decides before it reads the name is kept or
  dropped as the rest of the predicate says.

A name the scope has but that holds None at run time, such as an extern
with no default, reads the same way.

A name the stream cannot see is not always resolved nowhere. A producer
wire's comprehension is bound in a scope (`StreamerValue::outer` holds
the names it reads that the scope has), and a host that compiles a
comprehension bound in a scope passes that scope's names
(`CompiledComprehension::from_ast_in`). A name only that scope has is
one a traversal resolves and a stream cannot: the stream compile refuses
a source that reads one with `ValidationError::ContextRequired` and a
predicate that reads one with `ValidationError::PredicateContextRequired`
(§9.5.2). These are limits of the stream surface, which has no scope,
not unbound names. A name that scope does not have either is V3, which
the stream compile refuses as a traversal's compile does.

**Axiom V4 (strategy input-shape contract).** Each named
ordering strategy declares its accepted input `IndexFn` shape in
§3.6. The validator computes the immediately-ordered
comprehension's `IndexFn` per the metadata algebra (§10.7) and
rejects when the input's variant does not satisfy the strategy's
declared requirement. *Reason:* every named strategy is a
permutation of an index space; its mathematical definition
requires *some* closed-form addressing of the input. Inputs
whose `IndexFn` is `None` (e.g. a raw `filter` output —
filter destroys index addressability) have no index space for
the strategy to permute, so non-`Lex` strategies over them are
mathematically undefined.

The §3.6 table is the per-strategy reference. The summary:

- `Lex` accepts any input, including `None` (it's a pass-through
  over the input's natural enumeration).
- Every other named strategy requires the input's `IndexFn` to
  be non-`None` — i.e. the input must be a `cartesian`, a `zip`
  (any mode), a `union` of index-addressable children, a
  `clause` (which is a 1-axis `Lattice`), or an `order`. The
  geometric strategies (`Extrema`, `Shells`, `Diagonal`,
  `Antidiagonal`) also refuse a `union`'s `Concatenation`, which is no
  one lattice (`extrema requires a cartesian input; got union`).
- An untruncated `Lex` order passes its input's `IndexFn` through.
  Every other order's output is a one-axis `Lattice` of its selection
  (§3.6), except a truncated `Lex` over an input with none, which
  streams and has none.
- A strategy that selects from the shape reads through the
  untruncated orders directly under it (§7.4 O1), so
  `order(order(c, shuffle), halton, 4)` is judged as
  `order(c, halton, 4)`.
- Under V5, a `filter` wrapping an index-addressable
  input does NOT destroy the underlying addressability for V4's
  purposes. V4's check looks through one filter layer.

V4 is **not** a usefulness filter — degenerate-but-defined
compositions (e.g. `Extrema` over a 1-D `Lattice` yielding
`{first, last}`) pass V4 and are flagged by §5.8's warning
mechanism, not rejected.

**V4 enforcement timing (per §10.7.8).** V4, like every axiom
in this section, is decided on the **tree as written**, before any
rewrite. The compile stage (`validate`, run by
`CompiledComprehension::from_ast` and by the `for` lowering) judges
the tree after flattening its context-free sources (§10.7.7) and
before the optimizer (§10) sees it, so acceptance is a property of
the source text: the stream, which compiles the optimizer's rewrite,
and the traversal, which evaluates the tree as written, accept and
refuse the same comprehensions. Every rewrite keeps an accepted tree
accepted (§10.2), and a judgment never depends on how a node is
wrapped: an operand under an untruncated `Lex` order, which R0a
drops, is judged as it is judged bare.

V4 fires again at strategy-invocation time against the
[`EvaluatedSource`](#1076-the-evaluatedsource-contract) the strategy
receives. For statically evaluable sources (per §10.7.0's
eval-class partitioning — `Literal` / `IntRange` /
`ContinuousInterval` / context-free generators flattened per
§10.7.7) the evaluated shape is the one the validator judged, and a
tree the validator accepts is never refused at a strategy. A
context-required source is judged by what its text declares (a
cardinality hint, or an unknown count), and the invocation-time
check against its evaluated shape is the authoritative one. The
axiom is the same at both times.

**V4 + dependent Cartesian.** When a `cartesian`'s children
have cross-references (dependent product per §3.2), the
result is *not* a regular n-D lattice — the "shape" of the
inner clause varies per outer-clause value. Named strategies
other than `Lex` are mathematically undefined over a
dependent product, which has no corners for extrema and no unit
cube for Halton samples. V4 rejects non-`Lex` strategies over a
dependent Cartesian. `Lex` is accepted because it is a
pass-through over whatever natural enumeration the dependent
walk produces. *Reason:* the strategies' geometric
interpretations require an independent product space; the
dependent case has no such space to permute over. Workloads
that need strategy-driven sampling over a parameterized space
must structure the parameterization as an outer scope (nested
for_each), with the inner `order(cartesian(...), strategy, n)`
operating over an independent inner product.

**Axiom V5 (filter is transparent to V4's input-shape check).**
`order(filter(c, p), strategy, t)` is valid whenever
`order(c, strategy, t)` is valid. The intermediate `filter`
node has `index_addressable: None` per §10.7's propagation
rules, but V4 looks through one filter layer when computing
the strategy's input `IndexFn`.

**What an order over a filter means.** The strategy ranks only the
tuples that pass the filter, by their **original** positions in the
filter's input, and keeps its truncation's worth of them:

- A strategy that truncates by count keeps `n` survivors in the order
  it ranks them, so `halton/n` yields `n` survivors whenever at least
  `n` exist, and fewer only when fewer survive.
- `extrema/k` keeps the first `k` strata that hold a survivor, each
  with only its survivors, so `extrema/1` is the most extreme stratum
  any survivor is in: never empty while anything survives.
- When every tuple survives, the order selects exactly what it
  selects without the filter.

Over `a in 0..3, b in 0..3`, `where {a} == 1 || {b} == 1 order
extrema/1` removes every corner, so it yields the four edge midpoints
`(0,1), (1,0), (1,2), (2,1)`; `where {a} != 0 || {b} != 0 order
extrema/1` removes one corner and yields the other three.

The order is a materialization barrier sized by the survivors on both
paths: the traversal and the stream's `ORDER_MATERIALIZE` (§9.1) test
the predicate on every tuple of the filter's input, then hold that
input and the positions the strategy keeps. The metadata counts at
most the smaller of the filter's bound and the truncation (at most
the bound for `extrema`, which truncates by strata; `shells` keeps the
first n positions, like every other strategy).
*Reason:* extrema-of-survivors and shells-of-survivors are
meaningful when the user wrote "extrema of (k, limit) where
k*limit ≤ 50"; the surviving corners are still corners of the
original (k, limit) lattice. Without this transparency rule,
every `filter` would force the user to reorder before
filtering, losing N1's filter-then-order vs. order-then-filter
distinction.

V5's transparency is **one filter layer**, not arbitrarily deep.
Validation judges the tree as written, so
`order(filter(filter(c, p), q), strategy, t)` is refused rather than
folded first; `order(filter(c, p && q), strategy, t)`, which the text
form `where p && q` writes, is accepted.

V5 applies **uniformly across cardinality classes**: V4's check
also sees the underlying `IndexFn::Continuous` / `IndexFn::Hybrid`
of a `Continuous` or `Hybrid` input wrapped by a filter, even though
the filter itself produces `ContinuousAtMost` / `Hybrid` (still
cardinality-reduced) with `index_addressable = None`. So
`order(filter(c_continuous, p), Halton, Some(n))` fires R2
push-down (Halton draws over the underlying continuous box) and
applies the predicate per drawn sample. In the continuous case,
"extrema of survivors" becomes "samples from the original box that
satisfy the predicate."

**Axiom V6 (discrete-bounded-required operations on unbounded
discrete inputs).** `order` with a materializing strategy
(every strategy except `Lex`) requires its discrete input to have
known finite cardinality (`Bounded(n)` or `BoundedAtMost(n)`).
Applying it to an `Unbounded` discrete comprehension is
invalid; validation rejects it with "V6: `<operator>` cannot
materialize a <cardinality> stream". *Reason:*
materialization assumes the stream fits in memory, and the
validator rejects a form that would exhaust memory at runtime.
A `zip` takes a child of unknown count in every mode: every discrete
source is a list once the traversal opens (a wire's, a placeholder's,
a generator's values), so a `Strict` or `Truncate` zip counts its
children then, and a `Strict` mismatch is V7's runtime error (§3.3).

V6 is the **discrete unboundedness** rejection. The companion
rejection for `Continuous` / `ContinuousAtMost` inputs is V8 —
continuous-without-sampling is invalid because it has no
canonical enumeration order at all (not just because it
wouldn't fit in memory). The two axioms partition the
"non-finite-discrete" space: V6 rejects an unbounded discrete
stream that is input to a barrier; V8 rejects a continuous measure
at the outermost dispense that has no enclosing sampling order.

**Axiom V7 (zip cardinality contract).** A `zip` under `Strict`
mode requires all children's cardinalities equal. A mismatch is a
runtime error, found where the shorter child ends: the zip delivers
the tuples before that point and then fails with `zip strict: child
lengths differ`, on every surface. Validation does not check it, so
a comprehension built in Rust meets it where it is evaluated; a
program's build does, after the sources it evaluates are evaluated,
and refuses a Strict zip whose children's lengths are all known and
differ, `` V7: zip in Strict mode: its children differ in length (`x`:
3, `y`: 4), … `` (§3.3). Additionally,
**all children of a `zip` (under any mode) must be discrete**
(`Bounded`, `BoundedAtMost`, or `Unbounded`). Continuous or
mixed-class children are rejected at parse time. *Reason:*
zip's lockstep semantics require an integer "i-th element"
notion; continuous sources have no integer index. Authors who
want two continuous coordinates paired together should either
(a) sample each first and zip the discretized outputs —
`zip(order(c1, halton/n, Some(n)), order(c2, halton/n,
Some(n)))` — or (b) compose into a cartesian and sample the
joint space — `order(cartesian(c1, c2), halton, Some(n))`.
Form (b) is usually what's intended.

**Axiom V8 (continuous requires explicit sampling + integrable
measure).** A comprehension whose cardinality is `Continuous` or
`ContinuousAtMost` cannot be dispensed directly. It MUST be wrapped
in an `order(_, strategy, Some(n))`
where the strategy accepts a Continuous input (per §3.6's
per-strategy input table) and `n` is finite.

Additionally, every `Continuous` source must declare an
**integrable measure** — a measure with finite total mass that
can be normalized to a probability distribution. The check
happens at parse time on the source:

| Source shape | Integrable? | V8 verdict |
|---|---|---|
| Bounded real interval + `Uniform` (e.g. `0.0..1.0`) | Yes (Lebesgue measure scaled by interval width) | Accepted |
| Unbounded real interval + named distribution (Normal, Exponential, Pareto, Beta on `[0,1]`, ...) | Yes (these distributions have proper probability measures even with unbounded support) | Accepted |
| Unbounded real interval + `Uniform` | No (uniform on unbounded support has no normalizable density) | Rejected: the algebra refuses it under V8, and the text grammar cannot write it, since a range needs both ends |
| Bounded interval + `Named(D)` where `D`'s support is incompatible with the interval | Case-dependent | Validator consults the distribution's declared support |
| An interval whose lower end is not below its upper end, or with a NaN end (`1.0..0.0`, `1.0..1.0`, `1.0..=1.0`), of either measure | No (it has no length to normalize over) | Rejected, naming the interval: ``V8: continuous source: clause `x`: the interval [1.0, 0.0) is inverted: its lower end is above its upper end`` |

*Reasons:* a continuous measure has no canonical enumeration
order — the mathematical object is a measure, not a sequence.
The order + truncation pair selects a finite,
deterministic, named traversal from the measure. Sampling
strategies (Halton, Sobol, Lhs) work by inverse-CDF mapping or
density-weighted point selection; both require a normalizable
density. Unbounded-uniform has no density, so no sampling
strategy can produce well-defined draws — rejecting at parse
prevents a runtime sampling failure with confusing root cause.

V8 is checked at the comprehension's outermost level. Continuous
subexpressions deep inside an AST are fine as long as some
enclosing `order(_, _, Some(n))` produces a finite traversal
before the AST is dispensed. The integrability check
fires at parse on every continuous source independently of where
it sits in the AST. Example:
`order(cartesian(clause(k, 1..10), clause(theta, 0.0..2π)),
Halton, Some(100))` is valid — the outer order samples the
hybrid discrete × Continuous space into 100 tuples, and the
continuous source `0.0..2π` is bounded so its uniform measure
is integrable.

**Axiom V9 (union class uniformity).** All children of a
`union` must be discrete (`Bounded`, `BoundedAtMost`, or
`Unbounded`). Continuous or mixed-class children are rejected
at parse time. *Reason:* union concatenates dispense sequences,
and continuous sources have no sequence to concatenate — the
mathematical object is a measure, not a stream. Authors who want
"samples from interval A or interval B" should sample each
continuous sub-space first and union the discrete outputs:
`union(order(c_a, halton/n_a, Some(n_a)), order(c_b, halton/n_b,
Some(n_b)))`. V9 is the union analogue of V7's zip restriction;
both keep the discrete-combinators free of the measure-theoretic
complexity that arises only when continuous sources are first-
class operands.

Forms each axiom accepts: a name of the scope a source and a predicate
read (V3), an order over one filter (V5, the edge midpoints above), a
zip of unknown counts in any mode (V6's exception), a hybrid space
sampled by an order (V8), and a union of sampled continuous spaces
(V9):

```polydat compile
input cycle: u64
extern limit: u64 = 4
extern ticks: vec_u64 = "[1, 2, 3]"
for k in 1..10, j in 0..{limit} where {k} > {limit} {
    a := u64_add(k, j)
}
for a in 0..3, b in 0..3 where {a} == 1 || {b} == 1 order extrema/1 {
    b2 := u64_add(a, b)
}
for (t, u) in zip_cycle({ticks}, {ticks}) {
    c := u64_add(t, u)
}
for k in [1, 2, 4, 8], theta in 0.0..6.283 order lhs/50 {
    d := f64_add(to_f64(k), theta)
}
for [
    for x in 0.0..1.0 order halton/4,
    for x in 2.0..3.0 order halton/4,
] {
    e := f64_add(x, 1.0)
}
```

Each axiom's refusal from the text form, as the compile reports it
under every pragma (V7's Strict mismatch is the run-time error of
§3.3):

```text
for (x, x) in (1..3, 1..3) { … }                                      # V1: `zip` binds the name `x` more than once
for [ for k in 10, limit in 10..20, for limit in 100..200, k in 100 ] { … }   # V2: tuple shape (limit, k) does not match (k, limit)
for k in 1..10, j in {nowhere} { … }                                  # V3: `nowhere` read by clause 'j' in `{nowhere}` is bound neither by the comprehension nor by the scope it is evaluated in
for k in 1..10 where {k} > {zz} { … }                                 # V3: `zz` read by predicate `{k} > {zz}` is bound neither by the comprehension nor by the scope it is evaluated in
for k in 1..10 where {k} > nosuch { … }                               # V3: `nosuch` read by predicate `{k} > nosuch` is bound neither by the comprehension nor by the scope it is evaluated in; a bare word in a predicate is a name, which nothing supplies: a string in a predicate is quoted, as in `"nosuch"`, and a scope's name is read as `{nosuch}`
for k in 1..10 where {kk} > 2 { … }                                   # V3: `kk` read by predicate `{kk} > 2` is bound neither by the comprehension nor by the scope it is evaluated in; did you mean `{k}`?
for k in 0..zz { … }                                                  # V3: `zz` read by clause 'k' in `0..zz` is bound neither by the comprehension nor by the scope it is evaluated in
for k in 1..4, j in 0..{k} order halton/3 { … }                       # V4: strategy `Halton` cannot take this input: input has no closed-form index function (a filter's output, a dependent cartesian, or a truncated Lex order over one)
for t in {ticks} order shuffle { … }                                  # V4: strategy `Shuffle` cannot take this input: input has no closed-form index function (a filter's output, a dependent cartesian, or a truncated Lex order over one)
for k in 1..10, limit in 1..10 where {k} * {limit} <= 50 order lex/3 order halton/2 { … }   # V4: strategy `Halton` cannot take this input: input has no closed-form index function (a filter's output, a dependent cartesian, or a truncated Lex order over one)
for (x, y) in (0.0..1.0, 1..3) { … }                                  # V7: zip in Strict mode: zip children must all be discrete; a continuous source was found
for x in 0.0..1.0 { … }                                               # V8: continuous source: it has no tuples to dispense until it is sampled; end it with a sampling order and a count, such as `order halton/16`
for [ for a in 0.0..1.0, for a in 2.0..3.0 ] order halton/4 { … }     # V9: union children differ in class: union children must all be discrete; a continuous source was found
```

The text form writes no filter directly over a filter: `where p where
q`, and a derivation's `where` over a producer that already filters,
conjoin into one filter (F1, §7.2). A text meets two filter layers in one
way only: `where p order s1 where q order s2`, where `s2` selects from
the shape and `s1` is untruncated, reads through the filter `q` and the
order `s1` under it (§7.4 O1) to `filter(filter(c, p), q)`, which V5
refuses:

```text
for k in 1..6, j in 1..6 where {k} > 1 order halton where {j} > 1 order halton { … }   # V4: strategy `Halton` cannot take this input: non-Lex strategy applied to nested filters; write them as one filter, `where p && q` (comprehension_forms.md §5 V5)
```

A truncated `s1` (`order halton/8 where {j} > 1 order halton`) is an axis
of its own (O2) and is taken, as is any `s2` that selects from the
sequence (`lex`, `reverse_lex`, `shuffle`), which reads through nothing.

### 5.8 Validation modes

V1 – V9 are about **validity** — failing any of V1, V2 and V4 – V9
produces an AST that has no defined meaning, and failing V3 one whose
only meaning is not what it says (§5); the validator rejects each
unconditionally, in either mode. There is a separate class of
*degenerate but defined* compositions that the validator
flags rather than rejects. These are mathematically well-formed
(the operator's definition applies, the dispense sequence is
deterministic, the resource bounds compute) but produce trivial
or surprising output that suggests the author may have meant
something else.

Two validation modes:

- **Permissive (default).** V1 – V9 enforced as errors;
  degenerate compositions emit a `ValidationWarning` containing
  the location, the degeneracy reason, and a suggested
  alternative if one exists. The comprehension compiles and
  runs. Warnings are reported in the validator's structured
  output (`from_ast_with`) and, in a compile, for every form that
  names a comprehension (a `for` statement, a producer and a
  derivation of one, a `fold` source, a tile's `@for` at the top and
  nested, a module body and a `for` body), at the statement that
  names it: on the tree's compile ledger, each once for the place it
  is written, as `BuildWarning::Comprehension`
  (`CompileLedger::build_warnings`, which a host reads from
  `Kernel::ledger`), and as a `ComprehensionWarning` event, at
  warning level, in the compile event log. The binary prints each on
  stderr (`warning: …`) for `check`, `run` (unless `-q`) and `viz`,
  lists it under `explain`'s `== warnings ==`, and counts and lists
  it in `--stats --report json` (`warnings`, `build_warnings`).
- **Strict (`polydat::iteration::comprehension::validate::Mode::Strict`).** Promotes
  every `ValidationWarning` to a hard error. Selected by a strict
  compile (`CompileOptions::strict`, the binary's `--strict`) and by
  `CompiledComprehension::from_ast_with(_, Mode::Strict)`. Used by
  workload-loading paths that want a clean bill of health. V3 is
  refused in this mode as in the other.

The degenerate-composition catalog:

| Pattern | Reason | Suggested alternative |
|---|---|---|
| `Extrema` / `Shells` / `Diagonal` / `Antidiagonal` over a 1-axis input | Strategy collapses to `{first, last}` or trivial walk | Use `Lex` truncation if the goal is "first and last"; restate over a multi-axis cartesian |
| `Lhs` over a 1-axis input | Equivalent to `Shuffle`; two names for one behavior | Use `Shuffle` explicitly |
| `filter(c, "true")` | The filter keeps every tuple | Remove the `where` |
| `filter(c, "false")` | Empty dispense sequence | If intentional, use an empty literal source; if not, the predicate is bug-shaped |
| A clause whose source is provably empty (`x in 5..5`, `x in 10..0 step 3`, a computed range the build evaluates to nothing, `x in (10 + 0)..5`) | It empties every cartesian it takes part in, so the whole traversal dispenses nothing. The warning says why: a range's start and end, its step when that walks away from the end, and, for a computed range, a bound that wrapped (polydat_grammar.md §6.2) | Usually a typo in the source; fix the source |
| `zip([c], _)` / `cartesian(c)` / `union(c)` | Singleton variant is identity (I1 – I3) | The optimizer's R0 elides these; the warning surfaces the redundancy at the source AST |

Each entry the text form writes compiles with a warning, and a strict
compile (`polydat check --strict`) refuses it:

```text
for k in 1..5 order extrema/1 { … }    # strict mode: `Extrema` over a one-axis input collapses to its ends; use `Lex` with a truncation, or restate over a multi-axis cartesian
for k in 1..5 order lhs/2 { … }        # strict mode: `Lhs` over a one-axis input is `Shuffle`; say `Shuffle`
for k in 1..10 where true { … }        # strict mode: the filter is always true; drop it
for k in 1..10 where false { … }       # strict mode: the filter is always false; the comprehension dispenses nothing
for k in 5..5 { … }                    # strict mode: `k in 5..5` has no values: it starts at 5, which is not below its end 5; every composition it takes part in dispenses nothing
for [ for k in 1..4 ] { … }            # strict mode: `union` over one child is that child; the wrapper adds nothing
```

A range whose bounds are expressions over no name is evaluated by its
bounds when the program is built (§10.7.7), so it is counted, and
warned about, as a literal one is. Its warning gives the bounds as the
build evaluated them, and names a bound whose integer arithmetic
wrapped, which is how a range meant to start below zero is usually
empty: `0 - 5` is the `u64` 18446744073709551611 (polydat_grammar.md
§6.2). The wrap is a warning of its own beside it:

```text
for k in (0 - 5)..=(10 + 0) step 5 { v := k }
# warning: `for k in (0 - 5)..=(10 + 0) step 5` at line 2, col 1: `k in (0 - 5)..=(10 + 0) step 5` has no values: it starts at 18446744073709551611, which is past its end 10, and its step of 5 walks up, away from it, because its start `(0 - 5)` wrapped: `0 - 5` is 18446744073709551611 as u64; every composition it takes part in dispenses nothing
# warning: clause `k in (0 - 5)..=(10 + 0) step 5`: `0 - 5` at line 2, col 1 wraps to 18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a signed value
```

A strict compile refuses the empty source, as it refuses any entry of
the catalog, and a source whose emptiness only its traversal finds (an
extern, a wire) is reported by the traversal's per-clause yields
(`ClauseYield`), not here.

The empty list is the exception: it has no element to say its
element's type, so `for k in []` is refused in every mode, as an empty
literal list is where nothing declares its type (polydat_grammar.md
§2.5): `` `for k in []` at line 2, col 1: element 'k': literal list is
empty ``.

An entry is added to the catalog together with its suggestion and a
test that exercises both permissive and strict modes. The catalog
does not attempt exhaustive coverage of unwise forms; it lists the
degenerate forms authors commonly write by mistake.

**Rationale: degeneracy is not a V-axiom.** V-axioms define what
a comprehension means. Validation modes report defined but likely
unintended shapes to the author without blocking them. Test automation, exploratory
sweeps, and code generation legitimately produce these shapes;
hard rejection would force defensive wrapping at the call site.

---

## 6. Boundedness and materialization

Every comprehension AST has two properties derivable at compile
time: its **cardinality class**, which says how many tuples it can
dispense, and its **memory footprint class**, which says how much
memory its evaluation holds. Each constructor derives both from its
operands by a fixed rule, so the resource use of any composition is
known before it runs.

### 6.1 Cardinality class

Polydat distinguishes six cardinality classes:

- `Bounded(n)` — discrete, exactly n tuples.
- `BoundedAtMost(n)` — discrete, between 0 and n tuples.
- `Unbounded` — discrete, no known upper bound (e.g. a
  generator or live stream).
- `Continuous { intervals, measure }` — a fully-continuous
  source whose value space is one or more real intervals with
  a defined **integrable** product measure (uniform on a
  bounded interval, named distribution with proper density,
  etc.). Cannot enumerate; must be sampled via an enclosing
  `order(_, strategy, Some(n))` per V8. The integrability
  constraint is V8's responsibility: unbounded interval +
  Uniform is rejected at parse (no normalizable density);
  unbounded interval + a named distribution like Normal or
  Exponential is accepted (these are proper probability
  measures). Note `intervals` is a vector: a clause over a
  scalar range produces `Continuous { intervals: [single],
  measure: ... }`; a cartesian of continuous clauses produces
  `Continuous { intervals: [...K-D...], measure:
  Product([...]) }`.
- `ContinuousAtMost { intervals, measure_at_most }` — a
  filtered continuous source whose measure has been reduced
  by the predicate. Still cannot enumerate without sampling.
- `Hybrid { discrete_axes, continuous_axes, measure }` — a
  cartesian whose children mix discrete and continuous
  classes. The discrete part is enumerable; the continuous
  part is measure-based. Like `Continuous`, requires an
  enclosing sampling `order(_, _, Some(n))` per V8.

Each constructor's cardinality is a function of its inputs:

| Constructor | Cardinality |
|---|---|
| `clause(_, source)` | `source.cardinality()` (any of the six classes) |
| `cartesian(c1, ..., cN)` | When **independent** (no cross-references between clause sources): discrete × discrete = product (Unbounded if any Unbounded); all-Continuous = `Continuous { intervals: [...K-D...], measure: Product([...]) }`; mixed discrete + Continuous = `Hybrid { discrete_axes, continuous_axes, measure }`. When **dependent** (any clause source references a prior clause's variable): the count is the dependent sum `Σ_{outer} |C_inner(outer)|`, which no operand's count states, so it is never reported as exact. It is `BoundedAtMost(product)` when every operand's count is bounded: a dependent source's declared count is the most it yields for any outer tuple, so the product bounds the sum. It is `Unbounded` when an operand's count is unknown, which a dependent source with no declared count is, and `Bounded(0)` when an operand is known empty. The independence pass (§3.2) determines which rule applies. |
| `zip(c1, ..., cN, Strict)` | common cardinality (a runtime error where a mismatch is found, V7). All children must be discrete; continuous or mixed-class children rejected by V7. |
| `zip(c1, ..., cN, Truncate)` | `min` of children's cardinalities. All children must be discrete (V7). |
| `zip(c1, ..., cN, Cycle)` | `max` of children's cardinalities (Unbounded if any are); `Bounded(0)` when any child is empty (§3.3); `BoundedAtMost(max)` when a child's count is only an upper bound. All children must be discrete (V7). |
| `union(c1, ..., cN)` | sum for discrete (Unbounded if any Unbounded). Continuous or mixed-class children rejected by V9. |
| `filter(c, _)` | discrete in → `BoundedAtMost`/`Unbounded` (existing rules); `Continuous` in → `ContinuousAtMost` with measure ≤ input measure; `Hybrid` in → `Hybrid` with reduced measure on the continuous axes and the same discrete-axis shape (filter cannot grow the space, only shrink the realized subset) |
| `order(c, _, None)` | `c.cardinality` (continuous stays continuous, unsampled) |
| `order(c, _, Some(n))` | for discrete: `min(c.cardinality, n)`, except `extrema/n`, which keeps n whole strata and so counts `BoundedAtMost(c.cardinality)`; for Continuous: `Bounded(n)`, the sampling strategy materializes n discrete samples; for a continuous space with a filter in it: `BoundedAtMost(n)`, since the redraws that replace rejected samples are capped; for `extrema/n` over a continuous box: at most its corners |

Operations propagate cardinality classes predictably. Four
upgrade/downgrade rules:

- `Bounded → BoundedAtMost` requires an explicit filter.
- `Continuous → ContinuousAtMost` requires an explicit filter.
- `Continuous → Bounded` requires an explicit `order(_, _,
  Some(n))` (this is V8 — the only way to enumerate a
  continuous source).
- `Hybrid → Bounded` requires an explicit `order(_, _,
  Some(n))` (V8 applies to Hybrid as well — the continuous
  axes still need sampling). The order's strategy must accept
  `IndexFn::Hybrid` per §3.6 (Shuffle, Halton, Sobol, Lhs,
  Extrema).

The Continuous classes are what make the algebra useful for
parameter sweeps over real-valued coordinates. Halton, Sobol,
and Lhs are *natively* continuous-domain strategies; over a
Continuous input they sample the underlying measure directly,
which is the strategies' mathematical definition (§10.2 R2).

### 6.2 Memory footprint class

Footprint reflects the **stream-first model**: every constructor
runs in per-tuple steady-state memory by default. The only nodes
that hold more than per-tuple state are the explicit
materialization barriers documented below.

| Constructor | Footprint | Justification |
|---|---|---|
| `clause` | O(1) above source's per-tuple state | Source is a stream producer (§3.1); one Value in flight per active position |
| `cartesian` | O(N) for an N-child node when every child is position-addressable; otherwise O(N) + the tuples of children 2..N | With addressable children the stream holds only its position. When any child is not addressable (a filter, for one, which is what R5 leaves under a cartesian), the first pull drains every child after the first into a cache and later pulls walk the cached product. The compiler decides which from the children's shapes and the op declares it (`CartesianHold`, §9.1). The cache is a working set bounded by the sum of those children's counts, and `check_bounds` reports it (§9.3). |
| `zip` (Strict/Truncate) | O(N) for an N-child node | Lockstep walk; one tuple per child in flight |
| `zip` (Cycle) | O(N) + the sum of the buffered children's bounds | Cycling re-emits earlier values. Per the operand plan (§3.3), an indexed child is read at position `i` modulo its length and holds nothing, one child streams and is rewound, and only the buffered children hold their tuples. |
| `union` | O(sum of the children's footprints) | One child is advanced at a time, and a finished child is kept, with whatever selection or buffer it holds, because a rewind starts again from the first child |
| `filter` | O(child's footprint) + O(1) per-tuple | Stream the child; evaluate predicate per tuple; emit or drop |
| `order` with `Lex` (un-truncated) | O(child's footprint) | Lex IS the enumeration order; identity I5 applies; no buffering |
| `order` with `Lex` truncated `Some(n)` | O(child's footprint) + O(1) counter | Stream first n then halt |
| `order` with any other strategy | **Materialization barrier**; see §6.3 | All other strategies must inspect a working set to reorder |

Critical consequence: **a well-formed AST's per-tuple steady-
state memory is constant in the dispensed-tuples count**, except
at non-Lex `order` nodes, which are explicit materialization
points, and at a cartesian with a child that is not
position-addressable, which caches its later children. Each is
declared by its op. The compiler can statically classify each AST as
"fully streaming" or "streaming-with-N-explicit-barriers"; the
total memory budget is the sum of the declared working sets
plus per-tuple constant overhead.

A user who constructs a comprehension AST and pulls one tuple from
the resulting streamer therefore pays O(1) steady-state cost per
pull, plus whatever the explicit barriers in the AST declare.
Computing the first tuple establishes the steady-state overhead of
every later pull.

### 6.3 The materialization barrier

A **materialization barrier** is a node that must inspect more
than one tuple of its input at a time to produce one tuple of
its output. The algebra has two natural barriers, both bounded
by their input's working set, not the full upstream, and the
streaming cartesian has a cache beside them, declared by its op and
bounded as they are (§6.2, §9.3):

1. **`order` with any non-`Lex` strategy** — the strategy reads
   a working set, applies its permutation, then emits.
2. **`zip(Cycle)` with buffered children** — cycling requires
   replaying earlier values. Under the operand plan (§3.3) an
   indexed child replays by position and the streamed child by
   rewinding, so only a buffered child holds its tuples. A cycle
   zip with no buffered child is not a barrier.

The barrier's working-set size is **not necessarily the full
input cardinality**. It is the smallest set the strategy needs
to produce correct output:

- `order(c, Lex, Some(n))` — no barrier; emit first n.
- `order(c, halton/n, Some(n))` over an index-addressable `c` —
  barrier of size `n`: push-down (R2, §10.2: computing the selected
  positions directly from the input's index space instead of
  enumerating the input) selects `n` positions of the cartesian
  lattice, and the order computes each tuple from its position as it
  emits it. Over an input that is neither index-addressable nor a
  filter, the order holds the input's tuples.
- `order(c, extrema/k)` and `order(c, shells/n)` — barrier of
  size `|c|`: both rank every multi-index of the input's index
  space before keeping the first k strata or the first n
  positions, so the working set is the whole index space while
  the selection is built. Afterwards the order holds only the
  selected positions.
- `order(filter(c, p), strategy, t)` — a barrier sized by the
  survivors: the predicate is tested on every tuple of `c`, and the
  order holds `c` and the positions of the survivors it keeps (§5
  V5).
- `zip(Cycle)` — barrier of size = the sum of the buffered
  children's bounds; unbounded if a buffered child has no bound,
  and no barrier if no child is buffered.

Push-down is the mechanism that keeps these working sets small: a
closed-form lattice-index computation selects the same tuples as an
enumeration of the input would, in O(output-size) memory. It is R2,
a compilation eligibility rather than an AST rewrite (§10.2): an
`ORDER_MATERIALIZE` evaluates its input by position (§9.1), so an
order's working set does not depend on whether the §10 optimizer
rewrote the tree (§12 item 5).

**Unbounded input at a barrier is refused, except at a zip.** A
non-`Lex` order over an unbounded input is a load-time validation
failure, regardless of whether push-down would have shrunk the
working set; it is reported as V4, because an unbounded input has no
index function and that check runs first. A zip in any mode is
accepted: its operands' counts may be unknown until the traversal
opens, when each is a list, so a `Strict` or `Truncate` zip pairs
them by the counts it then has, and a `Cycle` zip with two
unknown-count operands has a barrier that is unbounded until then
(§3.3).

---

## 7. Algebraic equivalences

These are the **rewrite rules** a normalizing pass or an
optimizer may apply. They are equivalences — the rewritten AST
produces a structurally-identical dispense stream (same tuples,
same order) from the same source values. Each rule's direction
of preference (left → right or right → left) is documented
where it matters for canonicalization or for performance.

### 7.1 Associativity

**A1 — union associativity:**
`union(union(a, b), c)` ≡ `union(a, union(b, c))` ≡
`union(a, b, c)`.
*Canonical form:* flat n-ary `union(a, b, c, ...)`.

**A2 — cartesian associativity:**
`cartesian(cartesian(a, b), c)` ≡ `cartesian(a, cartesian(b, c))`
≡ `cartesian(a, b, c)`.
*Canonical form:* flat n-ary `cartesian(a, b, c, ...)`.

**A3 — zip is NOT associative.** `zip(zip(a, b), c)` ≢
`zip(a, zip(b, c))` in general (the inner zip's tuple shape
becomes part of the outer's name set, changing what zips against
what). Flat `zip(a, b, c, modes...)` is the only canonical form.
The text grammar refuses a nested zip, and a nested zip has no text.
A tree built directly may hold a zip as a zip's child: validation has
no nesting check, and the two traversal evaluators and the stream
walk the child like any other, so the outer zip pairs the inner
zip's tuples with its other operands, each zip under its own mode.
No rewrite flattens it. The suite holds the three to each other, and
to that reading, over every pair of modes.

### 7.2 Filter conjunction

**F1 — chained filters fold:**
`filter(filter(c, p), q)` ≡ `filter(c, p && q)`.
*Canonical form:* one filter with a conjoined predicate. The
user-surface chain `... where p where q` exists for readability;
the AST stores one node.

### 7.3 Filter distribution

**D1 — filter distributes over union:**
`filter(union(a, b), p)` ≡ `union(filter(a, p), filter(b, p))`.
*Canonical form:* the distributed form (right side). R4 (§10.2)
rewrites a filter over a union into a union of filters, one per
child, and no rule folds a union of filters back into one filter
on top. A union whose children carry different predicates is
already in this form and is left as written.

The distribution is unconditionally safe because **Axiom V2
requires identical tuple shape across union children** (§5):
every name `p` could reference is bound by every child, so
"this predicate makes sense against child a but not child b"
is structurally impossible. V2 therefore lets the optimizer fire
D1 without any cross-child analysis; any relaxation of V2 would
restrict D1 correspondingly.

**D2 — filter does NOT distribute over cartesian.**
`filter(cartesian(a, b), p)` ≢ `cartesian(filter(a, q),
filter(b, r))` in general (cross-cutting predicates can't be
split into per-axis predicates without loss). When `p`
factorizes as `pa(vars-of-a) && pb(vars-of-b)` the optimizer
MAY push down to the cartesian children, but it's an
optimization, not an equivalence at the operator level.

**D3 — filter does NOT distribute over zip.** Same reason as
D2.

### 7.4 Order chaining

**O1 — a strategy that selects from the shape reads through an
untruncated order:** `order(order(c, s1, None), s2, t)` ≡
`order(c, s2, t)` when `s2` selects from its input's shape.

A strategy **selects from the shape** when it places each tuple by
its position in the input's index space: `halton`, `sobol`, and
`lhs` sample that space, and `extrema`, `shells`, `diagonal`, and
`antidiagonal` walk its geometry. An untruncated order under such a
strategy only permutes the tuples of the shape beneath it, each of
which keeps its position there, so the strategy chooses the same
tuples in the same order, and its own truncation `t` applies. A
strategy that **selects from the sequence** chooses by where a tuple
arrives: `lex` takes a prefix, `reverse_lex` reverses, and `shuffle`
permutes the positions it is given. After a permutation it chooses
differently, and both orders run:

```text
order(order(c, shuffle), halton, 4)   ≡ order(c, halton, 4)
order(order(c, shuffle), lex, 2)      = the first two shuffled tuples, not the first two of c
```

Which kind a strategy is belongs to the strategy
(`Strategy::selects_from_shape`), not to a list kept elsewhere. The
validator's V4 check and both evaluators read through the untruncated
orders under a strategy that selects from the shape, so the left side
costs what the right does and the optimizer leaves it as written
(R7, which folded it, is retired, §10.2). The inner order is
still validated as a node of its own, before the outer one: an inner
order that is invalid alone is refused, though the collapsed form
would be accepted. `order shuffle order halton/3` over a continuous
space fails V8 at the unsampled shuffle, and `order shells order
halton/2` over a union fails V4 at the shells. Over a filter (§5 V5) such a strategy reads through the
untruncated orders under the filter as well, ranking the survivors by
their positions beneath them, so `order(filter(order(c, shuffle), p),
halton, 4)` ≡ `order(filter(c, p), halton, 4)`, and with `p` = `true`,
which R0a drops, the two sides of O1 meet
(`strategies::ranked_filter`).

**O2 — outer order over truncated inner is NOT redundant:**
`order(order(c, s1, Some(n)), s2, t)` is meaningful: the inner
truncates to n in `s1` order; the outer reorders those n
survivors by `s2` and possibly re-truncates. The two-stage form
is the canonical way to express "the first n in this order, then
permuted that way."

The outer strategy selects from the inner order's output, which is one
axis as long as the inner selection (§3.6): its position `i` is the
tuple the inner order selected `i`-th. Every strategy accepts that
input, with the one exception §3.6 gives: a truncated `Lex` over an
input with no index function (a filter's output, for one) has none
either, so a non-`Lex` order over it fails V4. Otherwise `order(order(c, halton, 50), shuffle)` shuffles the 50 Halton
points, and `order(order(c, lex, 5), reverse_lex)` reverses the first
five tuples of `c`. A strategy that selects from the sequence over an
untruncated inner order selects over the same axis, and a strategy that
selects from the shape over one reads through it (O1).

Chained orders in the text form: O1's two lines, and O2's two
examples:

```polydat compile
input cycle: u64
for k in 1..10, limit in 1..10 order shuffle order halton/4 {
    a := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order shuffle order lex/2 {
    b := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order halton/50 order shuffle {
    c := u64_add(k, limit)
}
for k in 1..10, limit in 1..10 order lex/5 order reverse_lex {
    d := u64_add(k, limit)
}
```

The inner orders refused as nodes of their own (O1), and a non-`Lex`
order over a truncated `Lex` over a filter (O2's exception):

```text
for x in 0.0..1.0 order shuffle order halton/3 { … }                                              # V8: continuous source: continuous comprehension requires order(_, sampling-strategy, Some(n)) with finite truncation
for [ for k in 10, limit in 1..=5, for k in 100, limit in 1..=5 ] order shells order halton/2 { … }   # V4: strategy `Shells` cannot take this input: shells requires a cartesian input; got union
for k in 1..10, limit in 1..10 where {k} * {limit} <= 50 order lex/3 order halton/2 { … }        # V4: strategy `Halton` cannot take this input: input has no closed-form index function (a filter's output, a dependent cartesian, or a truncated Lex order over one)
```

**O3 — order does NOT distribute over union.** Reordering the
concatenation is a different operation than reordering each
piece independently. Both forms are user-writable and have
distinct semantics; the optimizer does not rewrite between them.

**O4 — order does NOT distribute over cartesian.** Same reason.
A cartesian's `Lex` order is "rightmost varies fastest"; an
imposed `order halton` mixes positions across axes in a way that
can't be factored back to per-axis permutations.

### 7.5 Filter ↔ Order non-commutativity

**N1 — filter then order ≠ order then filter (with truncation):**
- `order(filter(c, p), strategy, n)`: filter survivors get
  reordered, then first n picked. Always emits ≤ n tuples; the
  count depends on filter survival.
- `filter(order(c, strategy, n), p)`: first n in order picked,
  then filtered. Emits between 0 and n tuples; tuples that
  passed the truncation but fail the predicate are dropped,
  leaving a final count that may be much less than n.

Both forms are valid, distinct, and useful. The optimizer does
NOT rewrite between them; the user's authored form is the
intended semantic.

**N2 — filter then order = order then filter (without
truncation):** `order(filter(c, p), strategy, None)` ≡
`filter(order(c, strategy, None), p)`. Without truncation,
permutation and selection commute. The optimizer MAY prefer
the filter-first form (smaller working set for the order
materialization).

N2 needs the untruncated order to be a permutation of its input,
every tuple exactly once: an order that left a tuple out would drop
it from the right side while the left side, which ranks every
survivor (§5 V5), kept it. The sampling strategies hold to this over
a discrete input: an untruncated `halton` or `sobol`
is the input's tuples in the order the sequence first visits them,
and an untruncated `lhs` a seeded permutation of them (§3.6). An
order over a continuous space is always truncated (V8), so N2 does
not arise there.

---

## 8. The syntactic surface

The algebra is what the compiler manipulates; the author writes a
flatter surface that desugars to the algebra. The surface is
Polydat's own: the `for` construct of the statement language
([The Polydat Grammar](polydat_grammar.md) §16), whose lexer captures
the text after `for` as one token and passes it to the comprehension
parser unchanged, so only the comprehension parser defines the
surface. Each surface form maps to exactly one algebraic
constructor (or a small fixed chain).

### 8.1 The single `for` keyword

One keyword, `for`, opens every comprehension. The shape of the text
after it disambiguates which constructor:

```text
for var in source                              → clause(var, source)
for var1 in src1, var2 in src2, ...            → cartesian(clause(var1, src1), ...)
for (var1, var2) in (src1, src2)               → zip([clause(var1, src1), clause(var2, src2)], Strict)
for (var1, var2) in zip_truncate(src1, src2)   → zip([...], Truncate)
for (var1, var2) in zip_cycle(src1, src2)      → zip([...], Cycle)
for [ comprehension1, comprehension2, ... ]    → union(c1, c2, ...)
```

The trailing modifiers append `filter` and `order` nodes:

```text
<for-expression> where <predicate>             → filter(<for-expression>, <predicate>)
<for-expression> order <strategy>[/<n>]        → order(<for-expression>, <strategy>, <truncation>)
```

`where` and `order` chain in source order, producing nested
filter/order nodes per F1/O1 chaining rules.

Each row of both tables as a traversal:

```polydat compile
input cycle: u64
for k in 1..4 {
    a := hash(k)
}
for k in 1..4, limit in 10, 20 {
    b := u64_add(k, limit)
}
for (x, y) in (1..4, 4..7) {
    c := u64_add(x, y)
}
for (x, y) in zip_truncate(1..4, 4..9) {
    d := u64_add(x, y)
}
for (x, y) in zip_cycle(1..9, 4..7) {
    e := u64_add(x, y)
}
for [
    for k in 1..4,
    for k in 7..9,
] {
    f := hash(k)
}
for k in 1..9 where {k} > 3 order halton/3 {
    g := hash(k)
}
for k in 1..9 where {k} > 3 where {k} != 5 order shuffle order lex/2 {
    h := hash(k)
}
```

The `source` on the right of `in` is itself a small surface — list
sugar `[…]`, string comprehension `"…"`/`'…'`, the relaxed bare
form, spreads — resolved to the clause's bound sequence by the
rules in §3.1.1–§3.1.4 (semantics); the surface forms are
[The Polydat Grammar](polydat_grammar.md) §16.2.

### 8.2 Recursive composition

Wherever the surface allows a `<comprehension>`, the full set
of for-forms applies. This is the regularity property:

```text
for [
    for k in 10, limit in 10..20 where {limit} > 15,
    for k in 100, limit in 100..200 order halton/5,
]
```

The strings-as-sub-spaces shorthand (`for ["k in 10, ..."]`)
is not part of the text grammar: every member of a bracketed union is
introduced by `for`, and a member written as a quoted string is
refused ("union: members are introduced by `for`").

The union above as a traversal, and the refused string member:

```polydat compile
input cycle: u64
for [
    for k in 10, limit in 10..20 where {limit} > 15,
    for k in 100, limit in 100..200 order halton/5,
] {
    y := u64_add(k, limit)
}
```

```text
for [
    "k in 10",
    for k in 100,
] { … }   # union: members are introduced by `for`; found `"k in 10",` before the first
```

<a id="sec-canonical-text"></a>
### 8.2.1 Canonical text

A tree renders to canonical text, and that text parses back to the
same tree. `Comprehension::to_text` renders a tree and
`spec::parse_comprehension_algebra` parses text; the two are inverses
over the shapes the text can write, and rendering is idempotent. A
comprehension built programmatically therefore renders to the same
text as a written comprehension with the same tree.

When the parser would read a rendering back as a different tree,
`to_text` returns no text instead. A tree has no text when its shape
is outside the grammar of §8.1 (a filter under a cartesian, an order
under a zip, a nested cartesian). A source has no text when a literal
holds a value the text cannot write: a JSON value, or a string
containing a quote, a comma, or a bracket.

A traversal source (`ForSource`, the source of a `for` statement)
stores only the comprehension tree and renders its text from the tree
on demand (`ForSource::to_text`). Because there is no separately
stored text, the text and the tree cannot describe different
comprehensions, and a program cannot project one comprehension while
traversing another. Besides the tree, a source stores only its
position in the program text; it does not keep a copy of the text the
author wrote.

`ForSource::comprehension` constructs a source from a tree and refuses
a tree that does not round-trip: one with no text, or one whose text
parses back as a different comprehension. A shape on which the
renderer and the parser disagree therefore never becomes a source and
never enters a program. Such a refusal reports a defect in the
renderer or the parser, not an error in the program, and the
diagnostic says so.

Authors see one consequence: a source prints in canonical form rather
than as written, so `limit in 10,20,30` prints as
`limit in 10, 20, 30`. This is the projector's contract for sources
and expressions alike, idempotence rather than fidelity ([The Polydat
Grammar](polydat_grammar.md) §0.1).

### 8.3 Comprehensions as named values

A comprehension can be bound to a wire, making it a **producer**
that other comprehensions derive from. The wire's port type is
`Ext`, and its value is a reflected `StreamerValue` whose type name
is `Streamer` ([The `for` Construct](for_traversal.md) §3.1); the
reflected type name identifies the value at the wire level, and no
dedicated port-type variant exists. A derived comprehension names a
producer after `for`, since one keyword opens every comprehension,
and one producer may be the base of several derived expressions:

```text
base := for k in 1..100, limit in 1..100

// Three derived streamers from one base.
boundary := for base where {k} == 1 || {k} == 100 || {limit} == 1 || {limit} == 100
sampled  := for base order halton/50
fast_corner := for boundary order extrema/1
```

`base`, `boundary`, `sampled`, and `fast_corner` are four distinct
ASTs: a derivation is resolved at compile time by applying the filter
and the order to the base producer's AST, so derivations chain. Every
stream opened from any of them builds independent evaluation state
with its own dispense cursor (its position in the tuple sequence);
derived comprehensions do not share a mutable evaluation cursor.

The four producers, two of them traversed:

```polydat compile
input cycle: u64
base := for k in 1..100, limit in 1..100
boundary := for base where {k} == 1 || {k} == 100 || {limit} == 1 || {limit} == 100
sampled := for base order halton/50
fast_corner := for boundary order extrema/1
for fast_corner {
    a := u64_add(k, limit)
}
for sampled {
    b := u64_add(k, limit)
}
```

A derivation modifies its producer, so a producer's name alone is
refused:

```text
x := for base   # a producer expression needs comprehension text such as `k in 1..10`, or a derivation such as `base where {k} > 1` or `base order halton/5`
```

### 8.4 Inferred union (special case)

The parser supports `for k in 10, limit in ..., k in 100,
limit in ...` with repeated names inferring `union`. Under the
regular algebra this is a parser convenience — the disambiguation
runs after clause-list parsing and lifts to `union(cartesian(...),
cartesian(...))`. The canonical form is the explicit bracketed
union.

```polydat compile
input cycle: u64
for k in 10, limit in 10..20, k in 100, limit in 100..200 {
    y := u64_add(k, limit)
}
```

Each member is a cartesian of its own, so members of different shapes
are refused by V2:

```text
for k in 1..4, k in 5..8, j in 1..3 { … }   # V2: tuple shape (k, j) does not match (k)
```

---

## 9. The compilation model

The algebra compiles to a small operator language suitable for
either a stream-fusion compiler or a stack-machine interpreter.
This section specifies the compilation stages, the operators, the
correctness and resource-bound contracts of execution, and the
surfaces through which a compiled comprehension is consumed.

### 9.0 The stages

```text
source text / serde form / a tree built directly
        │ parse (§8) or construct
        ▼
canonical Comprehension AST
        │
        ├── flatten context-free sources (§10.7.0)
        ├── validate (V1–V9, §5)
        ├── derive metadata (§10.7)
        └── optimize to a fixed point (§10)
              │
              ▼
        immutable IR Program (§9.1)
              │
              ├── resource-bound check (§9.3)
              ├── the consumption surfaces (§9.5)
              └── the runtime evaluator, for a traversal
```

Each stage returns a well-formed value for the next or a typed error
(§9.7). A later stage never repairs an earlier one's invalid
representation. `from_ast`, the stream surface, runs the whole
sequence. The `for` lowering flattens static sources and validates,
and its traversal evaluates the tree as written: it does not run the
§10 optimizer, whose rewrites change cost and never the tuples (§10.1).

### 9.1 Operator IR

Every well-formed comprehension AST compiles to a finite
sequence of operators from this set. **Every operator is a
stream transducer.** Operands flow as `Stream<Tuple>` —
`advance() -> Result<Option<Tuple>, RuntimeError>` — never as
`Vec<Tuple>`. The
exceptions, the only places memory is held above per-tuple
state, are called out explicitly, each declared by its op: the two
materialization barriers and the cartesian's cache.

```text
PUSH_CLAUSE(name, source)
    Push a single-name tuple stream produced by `source`.
    Sources are themselves stream producers: their advance()
    yields one Value per call. The source is bound at runtime
    by the scope the stream is opened in, not eagerly
    enumerated here. Per-pull cost: O(1) plus source.advance().
    Steady-state memory: O(1).

CARTESIAN(N, hold)
    Replace the top-N stream operands with one stream that
    enumerates their cross product in lexicographic order. `hold`
    is the compiler's decision, from the operands' shapes, of how
    the operands after the first are held. Under `Positional`
    every operand's stream answers the tuple at a position and the
    product's size fits a position, so the operator computes each
    tuple from its position: per-pull cost O(N), steady-state
    memory O(N) plus one tuple. Under `Cached(bound)` some
    operand's stream only dispenses in order (a filter's, for
    one), so the first pull drains every operand after the first
    into a cache and later pulls walk the cached product. The
    cache is a working set of at most `bound` tuples, the sum of
    those operands' counts (§6.2, §9.3). A stream whose operands
    all prove addressable when it runs caches nothing.

ZIP(N, mode)
    Replace the top-N stream operands with their lockstep
    diagonal. Under Strict and Truncate the operator pulls one
    tuple from each child per output pull; per-pull cost O(N),
    steady-state memory O(N). Under Cycle the op carries the
    operand plan (§3.3): an indexed child is read at
    `i mod |child|`, the streamed child is pulled once per tuple
    and rewound when it runs out first, and each buffered child
    is drained once and replayed. It is a barrier only when some
    child is buffered, and its working set is the buffered
    children's bounds summed. An empty child empties the zip.

UNION(N)
    Replace the top-N stream operands with a stream that
    concatenates them in operand order. The operator drains
    operand i fully before pulling from operand i+1; only one
    operand is active at a time. Steady-state memory: O(active
    operand's working set).

FILTER(predicate)
    Wrap the top operand with a per-tuple predicate check. On
    each output pull the operator pulls from its child and
    re-pulls on rejection; emits the first accepted tuple. The
    operator holds no per-tuple state of its own. Streaming.

ORDER_STREAMING(Lex, truncation)
    A no-op pass-through (un-truncated) or a counter wrapper
    (truncated to `Some(n)`) that halts after n pulls. Lex IS
    the cartesian enumeration order, so the strategy adds
    nothing. Streaming.

ORDER_MATERIALIZE(strategy, truncation, seed, input)
    MATERIALIZATION BARRIER. The operator holds its input, the
    comprehension it orders, rather than taking a stream operand:
    it pops nothing and pushes one stream, and no IR is emitted
    for the input. On first pull it evaluates the order as a
    traversal evaluates it (the runtime evaluator of §9.0), in
    the empty scope: the strategy selects positions from the
    input's evaluated shape and length, V4 refuses a shape the
    strategy does not accept, and the operator emits the selected
    tuples as a stream, computing each one as it is emitted. What
    it holds is the traversal's working set: over an
    index-addressable input, the selection alone, O(output)
    (§10.2 R2); over a filter, the filter's input and the
    positions of the survivors the strategy keeps (§5 V5); over
    any other input, the input's tuples; over a continuous axis,
    the samples. A failure is returned on that pull and on every
    pull after it.

    Allowed strategies: the full §3.6 taxonomy minus `Lex`
    (Lex compiles to `ORDER_STREAMING`, not this opcode) —
    `ReverseLex`, `Shuffle` (PRNG seed captured at
    materialization), `Halton`, `Sobol`, `Lhs`, `Extrema`,
    `Shells`, `Diagonal`, `Antidiagonal`. Per-strategy input-
    shape requirements and continuous behavior are documented
    in §3.6's strategy table. There is no user-defined
    "Custom" strategy in the algebra — user-authored ordering
    compiles to one of the named strategies or is rejected at
    parse time.

DISPENSE
    Bind the top stream as the comprehension's result. The
    consumer pulls from this stream.
```

Compilation from AST to IR is a bottom-up tree walk: each AST
node emits its children's IR sequences in left-to-right order,
then its own operator(s). `cartesian`, `zip`, `union` use
N-arity opcodes; `filter` and a `Lex` order use unary wrappers;
a non-`Lex` order emits one `ORDER_MATERIALIZE` holding its
input's subtree, and nothing for the subtree itself.

**IR as immutable public API.** The compiled IR sequence is
exposed via `polydat::iteration::comprehension::ir::Program` as a
`#[non_exhaustive]` `Vec<Op>` accessible by value. Consumers
may inspect the sequence (e.g. for cost estimation, tracing,
or alternative backends) but cannot build one or mutate it:
`ir::compile::compile` is the only path from AST to IR and takes a
validated tree (`validate::Validated`, §9.6), the optimizer (§10)
is the AST→AST pass required before it (`Validated::optimized`),
and the resulting program is immutable. A program serializes, for
display, and does not deserialize.

### 9.2 Correctness contract

For any well-formed AST C, the compiled IR sequence Op(C) is
executed by one executor: a stack-machine interpreter
(`ir::interpreter`) that maintains a stream stack and processes
opcodes left-to-right. Its dispense sequence defines the IR's
meaning. Any other execution model, a stream-fusion compiler that
rewrites the sequence into one nested generator for one, would have
to produce **identical dispense sequences** (same tuples in the same
order), differing only in memory layout and throughput. No such
executor exists.

### 9.3 Resource bounds

For any well-formed AST C, the compiled IR's peak memory usage
is a closed-form sum over the program — **no term grows with
the dispensed-tuple count for streaming nodes**:

```
memory(C) ≤
    O(depth(C))                                 // operator stack
  + Σ (per-operator steady-state, see §6.2)     // O(1) for streaming ops
  + Σ (zip(Cycle) buffered-operand bounds)      // barrier 1
  + Σ (ORDER_MATERIALIZE working-set size)      // barrier 2
  + Σ (cartesian cache of later children)       // §6.2, non-addressable children only
```

The first two terms are O(1) in the source cardinalities. The
operator stack's depth follows combinator arity, not tree depth: a
combinator's children are all pushed before it pops them, so a flat
N-clause cartesian reaches depth N. Each streaming opcode holds
O(N-arity) cursors plus one tuple. The remaining terms are the only
places memory scales with source size. The two barriers are explicit
in the AST; the cartesian cache follows from the shape of the
cartesian's children (§6.2) and is declared by the cartesian's op
(§9.1).

Each declared working set is an upper bound on what the op's stream
holds between pulls, counted in tuples, and for an order in tuples
and selected positions:

- `zip(Cycle)`: each buffered child's bound (§3.3); indexed and
  streamed children contribute nothing.
- `ORDER_MATERIALIZE`: the order's own count, which is the
  truncation or the input's count, whichever is less, and the
  input's count for `extrema/k`, whose truncation counts strata.
  With push-down (§10) the order holds its selection, one position
  for each tuple it emits; over a filter it ranks (§5 V5) that is
  the positions of the survivors it keeps, and the survivors
  themselves are not held; over a continuous space it holds its
  samples. Whatever the evaluation of the order's input holds
  besides is declared at the same op, one entry each: an inner
  order's selection, for one.
- `CARTESIAN` with a `Cached` hold: the sum of the counts of the
  children after the first.

What a strategy allocates while it selects and releases before it
returns is not part of a declared working set: `extrema/k` and
`shells/n` rank the input's whole index space on the way to their
selection (§6.3).

There are no other buffering, copy, or fan-out terms. Every
opcode either streams (O(operator-local state) per pull) or declares
what it holds at compile time. This closed-form sum is the complete
memory budget for combinatoric tracking.

The compile-time bound checker computes this expression
symbolically from the AST. A consumer can ask: "what is the
maximum memory this comprehension will hold at steady state?"
and get a numeric answer (when sources are bounded) or a
symbolic Unbounded with the barrier identified (when sources
are unbounded but the barrier-policy permits it via push-down).
`ir::bounds::check_bounds` reports one `Bound` for each working set,
at the position of the op that holds it, and
`ResourceBound::working_set_at(op)` sums them for one op. The
interpreter reports the other side: `TupleStream::holdings`, and
`CoordinateStream::holdings` on the consumption surface, list what a
running stream holds, one `Holding` for each op that holds any tuple,
naming the op. For every op, what is held is at most what is
declared. A bound is absent only where a count is unknown until the
program runs. An `ORDER_MATERIALIZE`'s input is evaluated by
position, not as streams, so it adds nothing to the stack depth or
to the count of streaming ops.

### 9.4 Compile-time guarantees

The well-formedness check (Axiom C2) plus the validity axioms
(V1-V9) plus the boundedness propagation (§6.1) collectively
imply:

1. Every AST that passes validation compiles successfully — no
   "valid AST that won't compile" cases.
2. Every compiled IR declares each working set it holds, and its
   peak-memory bound is derivable at compile time from the source
   cardinalities known then; a working set whose count is known only
   when the program runs is declared without a bound (§9.3).
3. Every compiled IR has a closed-form dispense-cardinality bound
   derivable at compile time, returning `Bounded(n)`,
   `BoundedAtMost(n)`, `Unbounded`, `Continuous`, or
   `ContinuousAtMost` per §6.1.
4. A consumer that renders or evaluates the whole tuple set needs a
   finite one, and refuses at compile time what is known not to be:
   a tile projection refuses a continuous source that no order
   samples, and a source whose declared cardinality is unbounded. A
   generator or a wire with no declared count (`hash_range(cycle,
   1000)`, a list wire, `partitions("*/4", {n})`) reports `Unbounded`
   because its count is unknown, not because it is infinite; its
   finiteness is the source's own contract, for a tile projection as
   for a `for` traversal, whose opening evaluates the whole tuple
   set.
5. Every IR with `ORDER_MATERIALIZE` over an `Unbounded` discrete
   input fails validation, reported as V4 because such an input has
   no index function (§6.3); every IR whose outermost
   cardinality is `Continuous` or `ContinuousAtMost` fails
   validation (Axiom V8), so neither is compiled.

None of the five depends on the optimizer. Validation judges the
tree as written (§5), and push-down for an order is R2, a
compilation eligibility applied to whatever tree is compiled
(§10.2). A streaming surface (`CompiledComprehension`) compiles the
optimized tree (`Validated::optimized`), whose rewrites reduce the
work an evaluation does (§10.6); the un-optimized AST is the
correctness reference the optimizer's equivalence tests compare
against.

### 9.5 Consumption surfaces

A compiled comprehension is consumed at two distinct **orders**:
as plain coordinate tuples, or as kernels with a tuple already
bound. The orders are not levels in a single pipeline; they are
independent, first-class consumption modes that share the compiled
IR but keep separate dispense state.

#### 9.5.1 The two orders

**First-order: coordinate tuples.** Each `advance()` on a
`CoordinateStream` returns the next named coordinate tuple, one
`Vec<(String, Value)>`, and nothing more; it returns `Ok(None)` when
the comprehension is exhausted and `Err` when evaluation fails
(§9.5.2). These are the tuples §9.1's `DISPENSE`
opcode produces. The consumer uses the tuple however it needs:
inspection, logging, export to another system, or input to a
non-polydat computation.

**Second-order: scoped kernel instances.** Each `advance()` on a
`ScopedKernelStream<K>` returns the next `ScopedKernelInstance`: the
coordinate tuple together with a child scope of the parent kernel in
which the tuple's values are bound as scope variables. The consumer
runs that scoped kernel as it would a standalone kernel, without
binding the coordinates itself.

The second order is a **functor** over the first: every
`ScopedKernelStream` is conceptually the image of a
`CoordinateStream` under the mapping `coords ↦
parent_kernel.scope(coords)`. But the spec does **not** model
the second-order stream as a Rust-style `.map()` view over the
first. The two are independent first-class streams (see §9.5.2).

#### 9.5.2 The surfaces and the independence contract

The surfaces are factory methods on the compiled comprehension
(`surfaces::CompiledComprehension`, obtained by `compile(&ast)` or
`from_ast`, each of which validates the tree before it compiles it):

```text
CompiledComprehension::coordinate_stream(&self) -> CoordinateStream
CompiledComprehension::scoped_kernel_stream<K: KernelScope>(&self, parent: K) -> ScopedKernelStream<K>
CompiledComprehension::scope_once<K: KernelScope>(&self, parent: &K, coords: &Tuple) -> Result<ScopedKernelInstance<K::Scoped>, RuntimeError>
```

Each stream's `advance()` returns `Result<Option<_>, RuntimeError>`:
`Ok(Some(_))` for the next item, `Ok(None)` when the comprehension is
exhausted, and `Err` when evaluation fails partway, as a strict zip
does when one operand ends before another
(`RuntimeError::ZipLengthMismatch`). A stream reports an error at the
point it discovers it, so the items before it stay delivered. As
iterators the streams yield `Result` items, yield an evaluation error
once, and then end.

A second-order stream has one error that does not end it: a tuple
the parent refuses to bind. The stream yields
`RuntimeError::ScopeBind`, carrying that tuple and the parent's
`KernelError`, and has already moved past the tuple, so the next
`advance()` binds the next one.

- `coordinate_stream()` returns a new first-order stream positioned
  at the first tuple.
- `scoped_kernel_stream(parent)` returns a new second-order stream;
  `parent` is the kernel scope each tuple is bound into.
- `scope_once(parent, coords)` binds one given tuple `coords` into a
  child scope of `parent` and returns that single
  `ScopedKernelInstance` (§9.5.3), or `RuntimeError::ScopeBind` with
  `coords` when the parent refuses them.

`KernelScope` is the parent's side of the second order: its
`scope(coords)` binds a tuple into a child scope of that parent and
returns `Result<Self::Scoped, KernelError>`; the surfaces report its
refusal as `ScopeBind`. `PolydatKernelScope::new(canonical, parent)`
implements it over a canonical kernel, an `Arc<PolydatKernel>`, and
the enclosing parent, an `Arc<dyn Kernel>` on any engine; its refusal
is the binder's (`PolydatKernel::for_iteration`): a tuple element the
canonical program does not declare (`WriteError::UnknownWire`) or
whose input refuses it, a parent value an input refuses
(`WriteError::FromParent`), or a const that fails at initialization. A `StreamerValue`, the value on a producer wire, exposes
`compiled()` and `coordinate_stream()` over the same factories
([The `for` Construct](for_traversal.md) §3.1); both return a
`Result`, failing when the comprehension does not compile. These
surfaces supply no names (§5 V3). `compile` / `from_ast` compile
with no enclosing scope, so a name the comprehension reads and does not
bind is resolved nowhere, and the compile refuses it in either mode
with `ValidationError::V3UnresolvedNames`, as a traversal's compile
does.
`from_ast_in`, and `StreamerValue::compiled` for a producer wire, whose
comprehension reads the names of the scope the wire is bound in, tell
the names that scope has apart: a context-required source (§10.7.0: a
source that references a coordinate, parameter, or wire of that scope,
or an earlier axis of a dependent product) has no coordinate stream,
and the compile refuses it with an error naming the clause and the
names it needs (`ValidationError::ContextRequired`). A filter whose
predicate names what its tuples do not bind, as `{k} > {limit}` over a
comprehension that binds only `k` in a scope that has `limit`, needs a
scope the same way, and the compile refuses it with
`ValidationError::PredicateContextRequired`, naming the predicate and
those names. Those names are resolved on the traversal surface below. A
name the scope does not have is not among them: it is V3, refused on
the stream as on the traversal. A `StreamerValue` holds the same
comprehension in either case.

The following diagram shows the consumption surfaces and what each
one produces.

![A comprehension tree or a producer wire's StreamerValue compiles to a CompiledComprehension, whose three factories produce a CoordinateStream, a ScopedKernelStream, or one ScopedKernelInstance; a for traversal evaluates the tree in the body's scope and produces a TraversalStream of activations](../diagrams/comprehension_forms-surfaces.png)

The `for` construct's traversal surface, `TraversalStream`
([The `for` Construct](for_traversal.md) §3.6), is a third form
built on the same evaluation: opening a traversal evaluates every
source through `runtime::evaluate_indexed` in the body's scope and
holds the tuples by position, and each `Activation` computes its
tuple from its position and is a kernel of its own over the
body's program with one tuple bound. An activation runs on any of the
four engines (the interpreter, the closure tier, native, and pure
native); pure native, as for any program, refuses a body containing a
node without a native lowering. A tile
projection consumes a comprehension the same way per render.

Each call to `coordinate_stream` or `scoped_kernel_stream`
returns a **fresh streamer** with its own dispense cursor. The
streamers share the underlying compiled IR (immutable per §9.1)
but allocate their own per-streamer state: cursor positions,
barrier working sets, PRNG draws for shuffle/halton/sobol/lhs.

The independence is **structural, not performance-driven**:

- Two `CoordinateStream` instances from the same comprehension
  produce identical dispense sequences but advance independently
  — pulling from one does NOT advance the other.
- A `CoordinateStream` and a `ScopedKernelStream` from the
  same comprehension produce dispense sequences whose
  coordinate tuples are identical (same order, same values) but
  advance independently.
- Two `ScopedKernelStream` instances from the same comprehension
  produce identical dispense sequences of scoped kernel
  instances and advance independently.
- Two traversals opened over the same producer, and two renders
  of the same tile, never share dispense state.

Every stream handle, of either order and in every form, has its own
dispense cursor.

#### 9.5.3 The one-shot map function

`scope_once(parent, coords)` is the **non-streamed** form. It is
a pure function that takes one coordinate tuple, `coords`, from any
origin (typically a `CoordinateStream` snapshot, a replay log, or a
manually constructed tuple), binds it into a child scope of
`parent`, and returns that single scoped kernel instance, or
`RuntimeError::ScopeBind` with the tuple when `parent` refuses to
bind it. It does not advance any stream and does not consult any
dispense cursor.

Replay and debugging tooling use this surface to run the kernel for
one known point: the coordinate tuple captured in a log entry, a
specific point in a parameter sweep, or a tuple a user interface
just emitted. These uses need a point query, not a stream. The `for` construct's random-access
`TraversalStream::activation(index)` is the same idea for
activations.

`scope_once` is also the **unit of work** that
`ScopedKernelStream::advance()` performs internally — pull one
coordinate tuple from the underlying IR, apply `scope_once` to
produce one `ScopedKernelInstance` or its `ScopeBind` error, return.
The function is
exposed publicly so callers can perform the same operation
without going through a streamer at all.

#### 9.5.4 Rationale for two orders

Exposing only `ScopedKernelStream`, with the coordinate stream as
an internal detail, would combine two separate concerns:

- **Coordinate enumeration** is what the algebra in §3–§10
  specifies. The coordinate tuple is the observable contract.
- **Kernel instantiation** is how a coordinate tuple becomes
  runnable: scope binding, kernel cloning, and possibly resource
  allocation. None of this belongs to the comprehension
  specification.

Separating the surfaces lets:

- Inspection / logging / export tooling work over coordinate
  tuples without paying the kernel-instantiation cost.
- Runners work over scoped kernel instances without the consumer
  having to write the `coords ↦ kernel.scope(...)` glue.
- Replay tooling pull a tuple from a log and call
  `scope_once` directly — no streamer needed.
- The polydat optimizer and metadata algebra stay focused on
  coordinate-tuple semantics; kernel concerns don't leak in.

#### 9.5.5 Folding: `fold`

A program consumes a comprehension a fourth way, without a host: it
folds the comprehension's tuples into one accumulator.

```text
fold(source, step, init)                 // acc := step(acc, tuple...) per tuple
fold(source, step, init, map: f)         // acc := step(acc, f(tuple...)) per tuple
s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: to_f64(_))
m := fold(for i in 0..{n}, welford_step, welford_init(), map: sample).mean
```

- `source` is a `for` expression or the name of a producer bound in the
  scope. Its tuples are visited in the comprehension's order, so a sum
  of floats adds in one order and every engine answers alike.
- `step` and the optional `map` are functions, as a module's function
  parameter takes them ([Module System](module_system.md) §8): a
  module or a library node by name, or a partial application with a
  hole `_` for each open parameter.
- Without a map, the step's open parameters after the first take the
  tuple's elements. With one, the map's open parameters take them, and
  the step's second open parameter takes what the map answers. The
  elements fill the open parameters **by name** when every element's
  name is an open parameter's name, a hole's alias counting
  (`mix(a: _ as b, b: _ as a)`), and **by position**, in the order the
  holes are written, otherwise.
- The accumulator is of the type the step answers, a value or a record,
  and `init` is a value of that type: a literal is taken as a value of
  it, a wire reaches it by the widening relation, and a record is of the
  same record type. A record accumulator is a record fold answers:
  `fold(…).mean`, `w := fold(…)`, `(n, mean, m2) := fold(…)`.
- The result is the accumulator after the last tuple, and `init` for an
  empty source. An accumulator that ends with a member that has no
  value is `None` on every member: the fold's answer is one value.
- The step receives what the map answers, `None` included, and decides
  for itself what a missing sample means. The standard library's
  reducers skip one (Library Catalog, "Reducers").
- A filled argument of the step or the map is an expression of the
  scope that writes the fold, evaluated there, as a module's arguments
  are: a literal and an expression of constants known when the program
  is built stay in the body, its constants declared there as
  themselves, so a constant parameter takes it; any other is computed
  once per fold evaluation on a wire the body reads. A record there is
  refused; pass the members the function reads.

A module as the step, a library node with holes and a map, a producer
as the source, and a step whose holes the elements fill by name (`x`
and `y` are its open parameters' names) and by position (`p` and `q`
are not, so they fill `y` and then `x`, the order the holes are
written):

```polydat compile
input cycle: u64
extern n: u64 = 8
sum_sq(acc: u64, i: u64) -> (acc: u64) := {
    acc := acc + i * i
}
area(acc: u64, i: u64, j: u64) -> (acc: u64) := {
    acc := acc + i * j
}
blend(acc: u64, x: u64, y: u64) -> (acc: u64) := {
    acc := acc * 100 + x * 10 + y
}
s := fold(for i in 0..{n}, sum_sq, 0)
f := fold(for i in 0..8, f64_add(_, _), 0.0, map: to_f64(_))
sweep := for i in 1..5, j in 1..3
a := fold(sweep, area, 0)
named := fold(for x in 1..3, y in 5..6, blend(acc: _, y: _, x: _), 0)
positional := fold(for p in 1..3, q in 5..6, blend(acc: _, y: _, x: _), 0)
```

A record accumulator, the standard library's Welford step and its
starting record, read whole, by member, and destructured:

```polydat compile
input cycle: u64
sample(i: u64) -> (x: f64) := {
    x := to_f64(i) * 0.5
}
w := fold(for i in 0..8, welford_step, welford_init(), map: sample)
spread := w.m2
m := fold(for i in 0..8, welford_step, welford_init(), map: sample).mean
(count, mean, m2) := fold(for i in 0..8, welford_step, welford_init(), map: sample)
```

The standard reducers, and a map that answers `None` for every odd
`i`: a step of the author's own receives the `None` and counts it, and
each reducer skips it, so `count` is 5 and `mean` is the mean of the
five even samples:

```polydat compile
input cycle: u64
sample(i: u64) -> (x: f64) := {
    x := to_f64(i) * 0.5
}
even(i: u64) -> (x: f64) := {
    x := value_if(i % 2 == 0, to_f64(i))
}
missing(m: u64, x: f64) -> (m: u64) := {
    m := if(has_value(x), m, m + 1)
}
sum := sum_of(for i in 0..8, map: sample)
mean := mean_of(for i in 0..8, map: sample)
var := variance_of(for i in 0..8, map: sample)
c := count_of(for i in 0..8, map: sample)
lo := min_of(for i in 0..8, map: sample)
hi := max_of(for i in 0..8, map: sample)
e := ewma_of(0.25, for i in 0..8, map: sample)
nones := fold(for i in 0..10, missing, 0, map: even)
count := count_of(for i in 0..10, map: even)
even_mean := mean_of(for i in 0..10, map: even)
```

A module whose parameter is the comprehension type `for` folds the
comprehension its caller passes ([Module System](module_system.md)
§8.1). A comprehension written as a call's argument ends at the comma
that begins no clause, so its list source is bracketed (polydat_grammar.md
§16.1). A `vec_u64` and a `vec_bool` wire are sources like any list:

```polydat compile
input cycle: u64
extern sizes: vec_u64 = "[4, 8, 16]"
extern flags: vec_bool = "[true, false, true]"
total(source: for, f: fn(...) -> f64) -> (s: f64) := {
    s := fold(source, f64_add(_, _), 0.0, map: f)
}
scaled(i: u64, k: f64) -> (y: f64) := {
    y := to_f64(i) * k
}
truth(b: bool) -> (n: u64) := {
    n := if(b, 1, 0)
}
t := total(for i in 0..4, scaled(i: _, k: 0.5))
u := mean_of(for k in [1, 2, 3], map: to_f64(_))
sz := sum_of(for z in sizes, map: to_f64(_))
trues := fold(for b in flags, u64_add(_, _), 0, map: truth)
```

**Memory and evaluation.** The source is never materialized. The
comprehension is evaluated by position (`runtime::evaluate_indexed`): a
range keeps its bounds, a range whose bounds are read from the scope
(`0..{n}`) among them, and each tuple is computed from its position
(`IndexedTuples::values_at`) into a buffer the fold keeps, so a fold
over ten million positions holds the accumulator and a few words. The
per-tuple body, the map and then the step, compiles once, when the
program holding the fold is built, as a body program, through the
carrier a `for` body and a tile's projection body use (`BodySource`). It
runs on the engine of the kernel evaluating the fold, native code when
the engine accepts the body and the interpreter's program where it
refuses it, as a tile's projection body falls back, in one body kernel
per program and engine that the evaluating state keeps. Per tuple the
fold puts the tuple's values and the accumulator on the body's inputs
and reads the new accumulator from its outputs: the tile renderer's
repeat loop, with the text sink replaced by the accumulator. A body
with a `const` or a state constant fixed at initialization
(polydat_grammar.md §8) is initialized once per evaluation, at its
first tuple, when what initialization reads is the enclosing scope's
(a filled argument's wire, the same for every tuple), and at every
tuple when it reads a tuple's element or the accumulator (`size: i +
1` in a map over `i`), which each tuple fixes anew. The build decides
which from the body program's graph (`FoldProgram::init_reads_tuple`).

**Rounds.** On the compiled engines a fold whose tuple elements are
each one 64-bit carrier (`u64`, `i64`, `f64`, `bool`), whose
accumulator members are each one 64-bit carrier or a string, and whose
body initializes once per evaluation, runs its body as **rounds** over
the body's slots (`kernel::SlotRounds`): the first tuple and the
starting accumulator are put through the typed write, and each round
after writes the tuple's elements and the accumulator as bits into the
slots they were written to, runs every step, and reads the new
accumulator's bits back. No `Value` is made and no port is looked up
per tuple, and a range's element is the last one plus the step. Native
and pure native run the body's pure native program, built with a second
function that runs every step straight, which a round enters once (bare,
or every round under one catch when the body calls a helper), and, for a
fold of one element over carriers, a third, a **range loop**, which runs
every round of an integer range in one call into native code: the loop
carries the round's number, the range's value and each accumulator
member the body reads, the carry, the element write and the round's
steps all in native code. The closure tier runs its raw closure
program, each round running every step but its copies and its
compile-constant steps (`RoundSteps`): every slot is written by one
step, so a step reads, through the copies that lead to its input, the
slot they copy, and the round's caller reads the accumulator there too.
A body that is not all native code (a node with no lowering), that has a
kit which may answer `None`, or a side channel, folds over typed values
as above. Every engine folds the same tuples in the same order through
the same steps, so it answers what the typed fold answers, bit for bit:

- A round whose native code meets a step's `None` (a division by zero)
  stops there, and that tuple and the rest are folded over typed
  values on the engine's own program, which carries the `None` on
  native (the step receives it) and names the node that answered it on
  pure native. The range loop leaves with the round's number and the
  accumulator as that round read it.
- A round on the closure tier whose step answers `None` is run again as
  an evaluation, which carries the `None` under the mask; one that
  leaves a `None` in the accumulator is read through the typed surface,
  and the rest are folded over typed values on the same kernel.
- A step that fails in a round is reported as any evaluation reports
  one (engines.md §3.4): the round is run again through the program's
  ordinary entry, whose failure path names the node and its inputs.

The rounds function carries what one step computes to the steps that
read it in registers. Each step's code stores its result in its output
slot and loads its inputs from theirs, as in every other function; in
the rounds function a load of a slot whose value the code already holds
is that value, and a store is removed when nothing reads the slot after
it in the round. What stays in the buffer is what a round's caller reads
after it, the accumulator's outputs, and what may be read from memory:
a slot a helper's call may read (every store before a call stays, and
every value is loaded again after it), and a slot the function loads
before it stores it. The range loop's head stores each carried member
into its input slot and the range's value into the element's, and its
tail loads each member from its output slot for the next round: the same
forwarding makes each of these the value itself, so a member goes from
the step that answers it to the step that reads it in the next round in
a register. The loop stores the members into their output slots after
the last round, and, where a round may leave at a step's `None`, each
carried member into its input slot per round, which is what its caller
reads then. The steps and their operations are the same, in the
same order, so the bits are the same; a round that fails is run again
through the ordinary entry, which computes every slot from the inputs,
and the kernel holds no unit current after rounds, so no slot a round
left unwritten is read as a result.

Release build, the CLI, one evaluation, instructions per tuple on the
interpreter, the closure tier, native and pure native:
`fold(for i in 0..{n}, f64_add(_, _), to_f64(cycle), map: to_f64(_))`
runs in about 1,700, 270, 13 and 13, and `mean_of(for i in 0..{n},
map: sample(i: _, c: cycle))`, a Welford record of three members with
`sample` the map `x := to_f64(i + c)`, in about 12,000, 1,400, 35 and 35
(the interpreter's figure is its own typed fold, with cones off; a fold
the interpreter reaches through a native cone runs its rounds, about 35).
A round of the Welford fold on native is about 35 instructions: the
body's code, the loop's test, count and value, and the carried members'
stores the division's `None` exit needs. The typed fold over one integer
range makes each tuple's value from its position, with no buffer and no
walk of the comprehension.

**Accumulators of any type.** The fold's compiled form carries every
accumulator member as its type rides: a number or a `bool` as its bits,
a 128-bit value as its limbs, and a string, a list or any other
by-reference value in a scratch entry of the evaluating state's own,
whose pair the member's slots publish. A fold over a string or list
accumulator (`fold(for i in 0..{n}, join, "")`, a record with a string
member) runs on every engine, pure native included. A string member
rides in the body's slots between rounds, as the pair of a string the
fold holds for it: after each round the string the round answered is
copied into it, in the storage it already has, and the next round reads
it there, so the step that reads the accumulator and the step that
writes the next one never share storage, and no `Value` is made and
nothing is allocated per tuple once the string has grown to its length;
the fold's answer is made from it once, after the last round. A list,
and a member of any other by-reference type, is folded over typed
values per tuple. A string built by interpolation (`acc := "{acc}{i}"`,
a `printf`) renders into the step's own string entry, reusing its
allocation, with each string argument read in place:
`fold(for i in 0..{n}, join, "x{cycle}")` runs in about 3,300, 1,700,
1,450 and 1,450 instructions per tuple over its first ten tuples, and
about 4,350, 2,300, 1,900 and 1,950 over a thousand, where each tuple
copies a longer string three times: into the rendering, into the
output's own entry, and into the string the fold holds.

`fold` is pure. It runs again only when an input it reads changes: the
starting accumulator, a name the comprehension reads, or a wire a
filled argument reads. A fold that reads none of these is a constant,
evaluated when the program is built.

Refused, each naming the fold: a source that is no comprehension; a
comprehension over a continuous source with no `order <strategy>/<count>`
to sample it, which has no finite tuple set; a step or a map that is no
function, or that names neither a module nor a library node; a map
whose open parameters are not one per element; a step whose open
parameters are not the accumulator and one per element (or the map's
answer); a map or a step that a tuple's element, the accumulator or
the map's answer does not reach, where the program says what the
function takes: a function parameter of the enclosing module by its
declared type, naming the parameter, and a module by its parameter
types (a library node's parameter is left to its call, which converts
what it can); a step whose result is no one type, or whose first open
parameter does not take back what it answers; an accumulator holding a
record of one member, at the top or nested, which a fold does not carry
(make it that member's value, or a record of two members or more); a
starting accumulator that is not a value of the step's result type; and
a filled argument that is a record.

```text
s := fold(3, f64_add(_, _), 0.0)                                   # `fold`: its source `3` is no comprehension; write a `for` expression (`for i in 0..{n}`) or the name of a producer (comprehension_forms.md §9.5.5)
s := fold(for x in 0.0..1.0, f64_add(_, _), 0.0)                   # `fold`: its source `for x in 0.0..1.0` ranges over a continuous source, which has no finite tuple set; add `order <strategy>/<count>` (halton, sobol, lhs, or shuffle) to sample that many points (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, 1.0, 0.0)                                 # `fold`: its step `1.0` is a value, not a function; pass a module or a library node by name, or a partial application with a hole `_` for each open parameter (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, nope, 0.0)                                # `fold`: its step `nope` is neither a module nor a library node; the step is a function: a module or a library node by name, or a partial application with a hole `_` for each open parameter (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, f64_add(_, _), 0.0, map: f64_add(_, _))   # `fold`: its map `f64_add(_, _)` has 2 open parameters, and the source's tuples have 1 element (`i`); the map takes the tuple's elements, one per open parameter (comprehension_forms.md §9.5.5)
s := fold(for a in 0..2, b in 0..2, u64_add(_, _), 0)              # `fold`: its step `u64_add(_, _)` has 2 open parameters, and it takes the accumulator and the tuple's 2 elements (`a`, `b`), one per open parameter in the order the holes are written (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, widen, 0)                                 # `fold`: its step `widen` answers a f64, and its first open parameter `acc`, the accumulator, takes a u64; a step takes back what it answers (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, f64_add(_, _), 0.0, map: g)               # `fold`: its map `g`: its parameter `x` takes the element `i`, a u64, which does not reach str (comprehension_forms.md §9.5.5)
s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: f)             # (in `total(f: fn(str) -> f64, n: u64)`, called as `total(g, 4)`) `fold`: its map: `f` is the function parameter fn(str) -> f64 of `total`, passed `g`, and its parameter `x` takes the element `i`, a u64, which does not reach str (comprehension_forms.md §9.5.5)
m := mean_of(for i in 0..4, map: g)                                # in `mean_of` called at line …, col 6: reducers.polydat line 170, col 10: `fold`: its map: `map` is the function parameter fn(...) -> f64 of `mean_of`, passed `g`, and its parameter `x` takes the element `i`, a u64, which does not reach str (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, u64_add(_, _), 1.5)                       # `fold`: its starting accumulator `1.5` is a f64, and its step `u64_add(_, _)` answers a u64; the start is a value of the type the step answers (comprehension_forms.md §9.5.5)
s := fold(for i in 0..3, keep(acc: _, x: _, w: p), 0.0)            # `fold`: the argument `p` of `keep` is a record {level: f64, stable: bool}, and a fold's functions take a record of this scope member by member; pass each member it reads (comprehension_forms.md §9.5.5)
m := mean_of(3, map: to_f64(_))                                    # module `mean_of`: its parameter `source` is the comprehension type `for`, and `3` is no comprehension; pass a `for` expression or the name of a producer (module_system.md §8)
v := mean_of(for k in 1, 2, 3, map: to_f64(_))                     # `mean_of` takes 2 arguments (`source`, `map`), and got 4
```

Here `g(x: str) -> (y: f64)` takes a string, `widen(acc: u64, i: u64) -> (r: f64)` answers an `f64`, and `p`
is a record of the scope (`p := stability(xs, 0.1, 2)`) that `keep`'s
parameter `w` takes. The last line is the bracketing rule above: in a
call's argument, `, 2` begins no clause and ends the comprehension.
A refusal raised in the body of a library module, `mean_of`'s `fold`,
names the program's call of it, and says that the position after it is
a line of the library's file (module_system.md §5).

**A function as an expression.** A `map:` or a `step:` written as an
expression with no hole that reads the comprehension's element names is
the function of those names ([carried_folds.md](carried_folds.md)
§3.4.1, §3.8): `map: to_f64(i)` is the module `(i: u64) -> (r: f64)`
answering `to_f64(i)`, its element filled by name; a step reads `acc`
and the elements. Another name of the scope it reads is a filled
argument, lifted as any is. Passed to a module's function parameter it
is passed on as written to the fold that uses it, so
`mean_of(for x in xs, map: x)` takes the elements themselves. A record
element of a stream reads its members (`map: s.rate`).

```polydat compile
input cycle: u64
extern k: f64 = 0.5
twice := fold(for i in 0..4, u64_add(_, _), 0, map: i * 2)
scaled := fold(for i in 0..4, f64_add(_, _), 0.0, map: to_f64(i) * k)
summed := fold(for i in 0..4, acc + i, 0)
```

<a id="sec-carried-folds"></a>
#### 9.5.6 Carried folds: a fold over a stream

A fold whose comprehension reads a stream (polydat_grammar.md §12.1),
one clause over it or a tuple clause zipping streams, is a **carry**
([carried_folds.md](carried_folds.md) §2 to §3.10). Its value is the
fold of the stream's whole history since the last reset, and it is not
recomputed at a read: each write of the stream (`Kernel::append`,
`append_columns`, `append_streams`, `close_segment`, `end_stream`)
folds the new elements into it once, through the body program and rounds
this section describes, on the kernel's own engine, and puts the
accumulator into slots of the carry's own. A read is a read of those
slots, on every engine and in every provenance mode, so a read advances
nothing, two reads between writes answer alike, and two writes with no
read between lose nothing. `fold` is a left fold, so the carry answers,
bit for bit, what `fold` answers over a list holding the whole history.

A carry's start and its functions read constants alone: literals, the
build's constants and `const`s (which `Kernel::init` may change, and so
restarts the carries that read one). Four named arguments of `fold`
belong to a carry:

- `last: N` folds the newest `N` elements (`N` at most what the stream
  keeps): refolded from the start at each write, or, with
  `unstep: f`, the inverse of the step (`welford_unstep`, `kahan_unstep`,
  `count_unstep`), carried two steps per element and refolded every `N`
  elements.
- `split: f` cuts the stream into segments. `f` answers a `bool` of the
  arriving element: its names, `cur`, `prev` (the element before it),
  `first` (the open segment's first), `acc` (the open segment's
  accumulator before it), `n` (how many the open segment holds) and
  `pos` (its position), filled by name, written as an expression over
  them or as a function. The element it answers `true` for opens the
  next segment; `split: false` closes none, leaving each close to the
  host (`Kernel::close_segment`). The fold's binding is then a product
  stream: each closed segment's accumulator is one element, read as the
  list of the newest `keep: K` (default 1), a record's members each a
  list (`phases.mean`), `stream_count(phases)` the segments closed and
  `stream_open(phases)` the open one. A fold over a product stream
  advances in the write that made the products. `end_stream` closes
  every open segment holding an element as its last product, down the
  cascade.

Over a stream of records (`for s in samples`), the element is a record,
`s`, read with dots; over a tuple clause (`for (r, t) in (rates,
times)`), `cur`, `prev` and `first` are the record of the clause's
elements by their names (`prev.t`). A function passed by name or as a
partial application takes them as the short form reads them: a map of
one open parameter takes the element's record (`rate_of(s: Sample)`,
`rate_of(cur: RT)` over a tuple clause), a step of two the accumulator
and that record, and a split's open parameters named `cur`, `prev`,
`first` or the element's name their records
(`phase_changed(cur: Sample, prev: Sample)`). The function form and the
short form of one function compile to the same body and answer the same
on every engine. The standard library's segmenting reducers,
`welford_segments`, `kahan_segments`, `count_segments`, `min_segments`,
`max_segments` and `ewma_segments`, each a module whose output is a
stream (polydat_grammar.md §12.1), take the source, the map, the split
and `keep` and answer the product stream of their accumulator.

```polydat compile
input cycle: u64
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 64)
extern xs: stream(f64, keep: 8)
w := fold(for x in xs, welford_step, welford_init())
window := fold(for x in xs, welford_step, welford_init(), last: 4, unstep: welford_unstep)
phases := fold(for s in samples, welford_step, welford_init(), map: s.rate,
               split: s.phase != prev.phase, keep: 16)
blocks := fold(for p in phases, f64_add(_, _), 0.0, map: p.mean, split: n == 4, keep: 8)
open_mean := stream_open(phases).mean
closed := stream_count(phases)
```

Refused, each naming the fold: a carry's start or filled argument that
reads anything but a constant (``its source reads a stream, so its
accumulator carries across appends, and its functions may read only
constants``), a source that is a cartesian, a filter or an order of a
stream, `unstep:` with no `last:`, `keep:` with no `split:`, `split:`
and `last:` together, `last:` past what a stream keeps, a split that
answers no `bool` or reads a per-cycle wire, any of the four over a
source that reads no stream, and, in a `for` body or a scope module, a
fold over a stream of the scope around it (``its source reads `xs`, a
stream of the scope around this one``), which would fold only the
elements the stream keeps. The worked examples, each with the host's
script and the values it leaves and the `polydat run --append` command
that feeds it from files, are `examples/streams_*.polydat`.

### 9.6 Core invariants

Eleven invariants the implementation keeps, each a consequence of the
sections above:

- **Stream-first execution.** On the streaming surfaces (§9.5) clause
  sources are stream producers, and materialization occurs only at
  an IR operation that declares it: a non-`Lex` order, a cycle zip
  with a buffered child, or a cartesian whose op declares a cache
  (§6.2, §6.3, §9.1). A `for`
  traversal holds its tuples by position (`runtime::evaluate_indexed`):
  opening evaluates every source, and each activation computes its
  own tuple from its position. On that path only a filter, a
  dependent cartesian, and an order that samples a continuous space
  hold their tuples, because none of them has a closed form over
  its operands (for_traversal.md §5.2).
- **Dependent Cartesian product.** Cartesian evaluation is a dependent
  product: each downstream source is evaluated in the environment
  formed by the tuple prefix already selected, and reduces to the
  ordinary independent product when no source depends on that prefix
  (§3.2). Non-lexicographic Cartesian ordering requires independence;
  validation rejects a strategy that would need random access over a
  dependent source.
- **Closed-enum behavior.** `IndexFn`, `NaturalOrder`,
  `Materialization`, `StrategyName`, and `ZipMode` are closed. Runtime
  callbacks and process-level strategy registration are not part of
  the contract; adding a variant requires exhaustive updates to
  metadata, validation, IR compilation, execution, serde, and tests
  (§14.4).
- **Immutable public IR.** `ir::Program` is constructed by the
  compiler and exposed by value through read-only operations. The
  compiler is its only constructor, from a validated tree: the
  constructor is private to the IR modules, and a program does not
  deserialize.
  Consumers do not mutate opcodes or stack effects, and
  `Program::stack_depth()` and the resource-bound pass agree with
  every opcode's declared stack effect (§9.1, §9.3).
- **Independent consumers.** Consumption surfaces may share an AST or
  IR program, but each has its own dispense cursor, strategy state,
  buffers, and kernel state; advancing one consumer cannot advance or
  invalidate another (§9.5.2, §14.3).
- **Deterministic seeded strategies.** Seeded strategies derive their
  state from the authored seed and stable structural identity. Thread
  scheduling, address layout, and iteration among sibling consumers
  do not alter the sequence (§3.6).
- **One canonical tree.** Every public input form, the text, the
  JSON and YAML spec forms, and the algebra built directly, normalizes
  to the same `Comprehension` tree, and no later stage branches on
  which form it came from (§8, §9.4). Two forms that would normalize
  to different trees without an authored distinction are a defect in
  the front end, not two dialects.
- **Validation is enforced here.** V1–V9 are enforced by the compile
  stage of every entry point (§5); a host or a compatibility parser
  never substitutes for them or bypasses them. The types carry it:
  `validate` returns a `Validated`, which holds the accepted tree and
  which nothing else builds from a tree, and the evaluators
  (`runtime::evaluate_indexed` and the rest), the IR compiler
  (`ir::compile`), a `Traversal`, and a tile's projection take a
  `Validated`, not a tree. `Validated::optimized` is the one rewrite
  that keeps the proof (§10.6 property 5). A `Validated` does not
  deserialize, so a tree that crosses a serialization boundary is
  validated again on the far side: the tile renderer validates each
  projection once, when it reads its skeleton, with its generator
  clauses as references to the render's inputs, and a render binds
  its generator values through the scope it evaluates in, rebuilding
  no tree ([Polytile](polytile.md) §7.1). V3 and the V8 check at
  the point of dispense depend on the surface and stay with each
  surface's compile (`check_names`, `check_dispensable`).
- **Total metadata.** Every accepted node has the full §10.7
  bundle; a node the propagator cannot describe is rejected, not
  passed through with a partial bundle.
- **Bounds before execution.** IR compilation preserves each opcode's
  declared stack effect. The resource-bound pass (§9.3,
  `ir::bounds::check_bounds`) is implemented and tested, and no surface
  calls it yet. The interpreter reports what a running stream holds
  (`TupleStream::holdings`), and the suite holds each op's holdings to
  its declared bound (§9.8).
- **One scope resolution.** A source or predicate resolves names
  through the kernel lookup (`kernel::interp`) and nowhere else, and
  a child scope over a tuple is built by the traversal activation
  protocol ([The `for` Construct](for_traversal.md) §3.2). A scope
  answers a name with its value and the type its wire declares
  (`Lookup::lookup_declared`, a `DeclaredValue`), and a source or
  predicate reads it as that type reads it (`<dyn Lookup>::lookup`): an
  `f32` or `f16`, carried as its bit pattern, is the `f64` holding its
  number, as for every untyped reader ([Type System](type_system.md)
  §2.3). So `where {w} > 1` compares the number an `f32` `w` holds,
  and `where {w}` reads the truth of the number, whichever scope it is
  read in: a traversal the kernel opens, `KernelLookup` over a kernel
  of any engine, the interpreter kernel, or a scope a host implements,
  which declares each value's type (or `dyn`, for a value known by its
  variant).

`EvaluatedSource` distinguishes source values from source
indexability: `IndexFn` is a runtime query over the evaluated source,
not a promise inferred from source syntax alone, and a caller consults
the evaluated contract before selecting an index-sampling strategy
(§10.7.6).

### 9.7 Error ownership

A consumer that adds source locations or context to an error
preserves its underlying category and causal chain. The classes
arise here:

- text parse errors are messages raised by the grammar crate's
  comprehension parser (`parse` and `spec::algebra_text`), and the
  specification document's shape errors by `spec`;
- algebra validity errors are `ValidationError`s raised by
  `validate`, except the three a stream surface raises when it is
  built with no scope (`ContextRequired`,
  `PredicateContextRequired`, `SourceFailed`), which come from
  `surfaces`;
- `ir` defines no error type: `check_bounds` returns its report as
  a value, and the interpreter is handed only programs the compiler
  built (§9.6);
- runtime source, interpolation, predicate, and strategy errors
  originate in `runtime`;
- parent/child contract errors originate in the nested-kernel
  protocol that binds a tuple into a body.

---

### 9.8 Verification surfaces

The invariants of §9.6 are checked by contract, not by a frozen number
of tests. Each contract below has coverage of its own in the suite, and
removing or weakening one requires replacement coverage in the same
change.

- **One canonical tree.** Every input form produces the same tree:
  the text, the specification document, and a tree built directly are
  compiled and dispensed against each other.
- **The worked examples of §11**, each compiled and dispensed as the
  section states.
- **Optimizer equivalence** (§10.6): each rewrite against the
  unoptimized tree as its oracle, by worked example and by property.
- **Predicate soundness** (§10.9): the recognizer's classification
  against evaluation, over generated predicates.
- **IR compilation and execution** (§9.1), end to end from a tree to
  a dispensed tuple sequence.
- **Resource bounds** (§9.3): each declared working set against what
  execution holds. Programs of every barrier kind (non-`Lex` orders,
  truncated and untruncated, over products, filters, and continuous
  spaces; zips in each mode; the cartesian cache) and compositions of
  them are run to their end and their streams asked what they hold
  (`TupleStream::holdings`). Every op that holds a tuple must have
  declared a working set with a bound, and hold no more than it
  (`tests/resource_bounds_verification.rs`).
- **The validation seal** (§9.6): each way around `validate` fails to
  compile (`tests/ui/comprehension_seal`), and a tree validation
  refuses reaches no evaluator and no stream.
- **Consumer independence** (§9.5.2, §14.3): siblings over one program
  advancing without disturbing each other.
- **Kernel and scope integration**: a comprehension evaluated in a
  scope, and the runtime evaluator's own units.
- **Source semantics** (§3.1, §10.7): each source's evaluation, its
  cardinality, and its sampling.
- **The `for` construct**: its syntax, its compile, its producers, and
  its traversal.

**The gate.** The authoritative local gate is `cargo ws-check`,
which runs the checks CI runs (`.github/workflows/test.yml`): the
format check; the suite under nextest, clippy with warnings denied,
and rustdoc with warnings denied, each with default features, with
no default features, and with all features; the doctests; a release
check of every target; the ignored `ui::` suite; and the packaging
check.

```text
cargo ws-check
```

Targeted suites serve development; they do not replace the gate at
handoff.

**Change evidence.** A behavior-changing patch names the clause of
this specification it changes, the canonical representation or stage
it affects, the old and new dispense or error behavior, the tests that
prove the new contract, and whether the parser's accepted forms or the
serialized forms change. A performance-only change passes the same
semantic gate: a benchmark never authorizes a different tuple stream.

## 10. Post-parse optimizer

The §6.2 footprint table and the §9.3 resource bound only hold
if the runtime sees AST shapes that the streaming-with-explicit-
barriers model can actually realize cheaply. A user-authored
expression like

```text
for k in 1..1_000_000, limit in 1..1_000_000 order halton/30
```

is well-formed (passes validity) and compiles to an `ORDER_
MATERIALIZE(Halton, Some(30))` over a 10¹²-tuple cartesian. An
order that enumerated its input before selecting would hold 10¹²
tuples to extract 30. This one does not: it selects 30 positions
from the cartesian's index space and computes each tuple from its
position, so its working set is 30 positions (§10.4).

This section is the catalog of rules that make such shapes cheap,
and they are of two kinds (§10.2). R1 and R2 are compilation
eligibilities: they apply, from the metadata, to whatever tree is
compiled, and they are what size an order's barrier
by its *output*, not its *input*. The rest are AST rewrites, applied
by the **optimizer**, a post-parse pass from an accepted tree to an
accepted tree (`Validated::optimized`, §10.6) that reduces the work
an evaluation does. A streaming surface compiles the optimized tree
(§9.4).

### 10.1 What "push-down" means here

A push-down rewrite **fuses a strategy into its input's
enumeration**. Instead of:

1. enumerate every tuple of the input,
2. apply the strategy to the materialized buffer,
3. truncate and emit,

the rewriter produces:

1. compute a strategy-specific selection function over the
   input's *index space* (without enumerating it),
2. emit selected tuples by lattice-index lookup against the
   input.

The barrier's working set shrinks from O(input cardinality) to
O(selection size). The output tuples are identical (the strategy
is a function of index space; what changes is the order of
operations).

This only works when the input's enumeration is *index-
addressable* — that is, when there's a closed-form bijection
from `0..cardinality` to the input's tuples. Cartesian
satisfies this (the lattice indices are the addresses). Zip
satisfies it. Filter does not (the bijection from index to
surviving tuple requires evaluating the predicate against
candidates). Union satisfies it (concatenation arithmetic).

### 10.2 Required rewrites and compilation eligibilities

The optimizer applies the following catalog. R0a, R0b, R4, R5 and
R6 are AST rewrites; R1 and R2 are metadata-driven IR
compilation eligibilities and do not emit a replacement AST. R3 and
R7 are retired, and their identifiers are not reused (see their
entries below).
Each rule preserves the dispense sequence per §7's
equivalences, and each keeps a valid tree valid: the validator
judges the tree as written (§5), and its rewrite is accepted too. The guards are
predicates over the **metadata algebra** specified in §10.7;
each rule's "when does it fire?" reduces to a pattern match on
the node's metadata bundle plus its operator and a small fixed
set of structural shapes. Rules that need predicate-shape
information (R5 below) consult the predicate analyzer in §10.9
and never read AST internals directly.

The catalog opens with two canonicalization rules (R0a, R0b)
that put the AST into a normal form so downstream rules don't
have to handle equivalent variants. Every AST that enters the
optimizer is canonicalized first; every R-rule from R1 onward
runs against the canonical form.

**R0a — identity elimination** (Axioms I1–I5 from §4.2):

- `union(c)` → `c` (singleton union)
- `cartesian(c)` → `c` (singleton cartesian)
- `zip([c], _mode)` → `c` (singleton zip)
- `filter(c, "true")` → `c` (trivially-true predicate, when
  the predicate analyzer's `PredicateInfo` proves this)
- `order(c, Lex, None)` → `c` (un-truncated Lex)

Each rewrite strictly decreases AST node count and never
inflates any metadata field. Without R0a, downstream guards
would have to enumerate variants (R5's "filter over a cartesian"
guard would have to also handle "a filter over a singleton union
containing a cartesian").

**R0b — associativity flattening** (Axioms A1, A2 from §7.1):

- `union(union(a, b), c)` → `union(a, b, c)` (flatten left)
- `union(a, union(b, c))` → `union(a, b, c)` (flatten right)
- `cartesian(cartesian(a, b), c)` → `cartesian(a, b, c)`
- `cartesian(a, cartesian(b, c))` → `cartesian(a, b, c)`

`zip` is NOT flattened per A3 (zip is not associative — nested
zips are a parse error and never appear in valid input).

Each flatten strictly decreases AST node count and produces a
canonical n-ary form that downstream rules can match without
enumerating nestings. After R0b a `union` or `cartesian` is
either a leaf (single-operand, eliminated by R0a) or a flat
n-ary node with no `union`/`cartesian` of the same type as a
direct child. A flat cartesian caches every operand after its first
when one of them is not addressed by position (§6.2), so flattening
can change what is cached, either way; R0b declares which
(§10.10.3).

R0a and R0b run to a fixed point before R1 fires. The combined
fixed point is the AST's *canonical form* — the unique
representative within its identity- and associativity-equivalence
class. The optimizer's idempotence (§10.6.2) and the
reducibility catalog's confluence (§10.10.5) both rely on this
canonical form existing and being reachable in finite time.

**R1 — `order(c, lex, t)` → `truncated_lex(c, t)`.** When the
strategy is `Lex` and the input enumerates in Lex order
(cartesian, zip Strict/Truncate), the order operator is a
counter wrapper, not a barrier. Compiles to `ORDER_STREAMING`,
not `ORDER_MATERIALIZE`.

**R2 — `order(c, strategy, Some(n))` → `indexed_order(c,
strategy, n)`** when `c.index_addressable.is_some()` and
`strategy` has a closed-form rule over `c`'s `IndexFn`. Fires
over cartesian, zip, union, and any other index-addressable
input — V4 (§5) already constrained the strategy to require a
non-`None` IndexFn, so the optimizer's job is just to recognize
the closed-form lookup, which the order op makes through its input's
`IndexFn` (`input_index_fn`, §9.1). Per-strategy
push-down rules:

- **Halton**: for discrete `Lattice`, emit n Halton-sequence
  indices over `[0, |c1|) × [0, |c2|) × ... × [0, |cN|)`, each
  the first time the sequence reaches it so that the n are
  distinct (§3.6), and look
  up each multi-index in the cartesian's enumeration. For
  `Continuous`, emit n K-D Halton points in `[0,1)^K` and map
  each to the input's intervals (affine for Uniform measure;
  inverse-CDF for named measures). For `Hybrid`, mix the two:
  discrete axes get integer Halton lookups, continuous axes
  get interval-mapped points. Working set: O(n) draws plus
  per-axis cursors. Halton is deterministic and self-
  correlating; the K-D continuous form is the strategy's
  *native* mathematical definition.
- **Sobol**: same shape as Halton, with a Sobol generator —
  also native to continuous, also handles Lattice / Continuous
  / Hybrid uniformly.
- **Lhs**: for discrete, pre-stratify the n samples by axis
  (one permutation of `0..n` per axis), then emit n tuples by
  zipping the per-axis permutations. When every axis has fewer than
  n values that zip would repeat tuples, so the n samples are the
  first n points of a balanced enumeration of the lattice (§3.6),
  which keeps them distinct; untruncated, that is every tuple once.
  For `Continuous`,
  stratify each axis's interval into n equal-measure bins,
  draw one sample per bin, zip them; this is the classical
  Latin Hypercube design over a real K-D box. For Hybrid,
  combine the two per axis. Working set: O(n · N).
- **Extrema** (k strata): for discrete `Lattice`, enumerate the
  lattice index space stratified by interior count, corners first
  (§3.6), and emit the first k complete strata. Working set:
  the lattice index space, which the strategy ranks by stratum;
  the selection it keeps is the chosen strata.
  For Continuous, the corners are the 2^N tuples formed from
  each axis's interval endpoints (with appropriate open/closed
  treatment); same selection logic.
- **Diagonal / Antidiagonal**: discrete `Lattice` only —
  per §3.6, these strategies reject Continuous inputs (no
  canonical step in a continuous space). Emit tuples whose
  index sum matches the strategy's diagonal walk. Working
  set: O(N) per emitted tuple.
- **Shells**: discrete only — per §3.6, "shells" in a
  continuous space is ill-defined without a discretization
  parameter, so Continuous inputs are V4-rejected. Emit
  tuples whose index falls on each shell in turn (per the
  strategy's shell partition). Working set: the lattice index
  space, which the strategy buckets by shell; the selection it
  keeps is the first n positions.

For strategies in this list, R2 makes `ORDER_MATERIALIZE` select by
index and look each selected position up, so its working set is its
output, not its input. It is still a barrier: nothing is emitted until
the strategy has chosen its positions.

R2 is executed on both paths. On the streaming surfaces
`ORDER_MATERIALIZE` over an addressable input holds only the
strategy's `Selection` and computes each selected tuple from its
position as it is emitted; over a filter of an addressable input it
holds that input and the positions of the survivors it keeps (§5
V5); over any other input it buffers the input first. On the
traversal path (`runtime::evaluate_indexed`) an order holds its
operand and the selected positions, and each activation computes its
tuple. Extrema and Shells rank the input's
whole index space while they select, so their working set is that
index space, not the selection (§6.3).

**R3 — retired.** It commuted `order(filter(c, p), lex, None)` into
`filter(order(c, lex, None), p)` (N2), but R0a's I5 drops every
untruncated `Lex` order, that shape included, before R3 was tried, so
it never fired.

**R4 — `filter(union(a, b), p)` → `union(filter(a, p), filter(b,
p))`** by D1 (§7.3 + V2). Each child becomes its own filtered
sub-pipeline. Every tuple is still tested once, so the rewrite costs
the same; it leaves each member's filter where R5 (a member that is
a cartesian) and R6 (a member that is a filter) act on it.

**R5 — `cartesian(c1, ..., cN) where {var-of-ci} == K` →
`cartesian(c1, ..., filter(ci, {var-of-ci} == K), ..., cN)`**
when the predicate factorizes per-axis and every per-axis
sub-predicate is **total** over the axis it moves to. Per-axis
filters are applied before the cartesian sees the surviving rows,
so each is tested once per value of its axis instead of once per
tuple. The cartesian then caches every operand after its first
(§6.2), a working set bounded by their counts that the filter as
written did not hold when the cartesian read by position: R5 trades
that memory for the compute and declares it (§10.10.2), and does not
fire where the cache would have no bound known at compile time.

A moved sub-predicate tests values the filter as written may never
test: every value of its axis, including those of a tuple an
earlier conjunct rejects (`&&` stops at the first false operand,
§10.9.1) and those of a product another axis empties. It moves only
when no evaluation of it can fail over those values, which the
optimizer reads off the compiled predicate tree against the kind of
value each element's source declares (a range yields integers, a
literal list of one kind yields that kind, a continuous interval
yields floats; any other source's kind is unknown). A predicate is
total when:

- every `{name}` has a known kind;
- `&&`, `||`, and `!` apply to total operands, every value having a
  truth (§10.9.1);
- an ordering comparison (`< <= > >=`) compares numbers with
  numbers, strings with strings, or booleans with booleans, while
  `==`, `!=`, and `in` compare anything;
- arithmetic (`+ - * ** / %`) has numeric operands and divides only
  by a non-zero constant;
- it calls no function, casts nothing, and uses no bitwise operator,
  since each of those can fail.

Otherwise the filter stays where it is written. Over `k in 1..9,
w in ["a", "b"]`, the filter `{k} > 5 && {w} == "a"` moves both
conjuncts, and `{k} > 5 && {w} > 2` moves neither: ordering a string
against a number fails, and the filter as written tests `{w} > 2`
only where `{k} > 5`.

**R4 and R5 keep a ranked filter as written.** A non-`Lex` order over
a filter ranks the survivors by their positions in the filter's
input (§5 V5), so reshaping that input would move the positions it
ranks by. Neither rule fires on a filter a non-`Lex` order ranks,
whether directly or through the untruncated orders a strategy that
selects from the shape reads through (§7.4 O1).

**R6 — chained filter folding** (F1): `filter(filter(c, p), q)`
→ `filter(c, p && q)`. One predicate is one expression evaluation
per tuple instead of two, and since `&&` stops at the first false
operand, the fold tests `q` on exactly the tuples the chain did.

**R7 — retired.** It folded `order(order(c, s1, None), s2, t)` into
`order(c, s2, t)` when `s2` selects from the shape (O1), but the
evaluation and V4 already read through that inner order, so the fold
changed neither cost.

### 10.3 Worked example: zip with computed permutations

This example shows how push-down (R2) keeps a **zip with a computed
permutation**, a strategy applied over a zip, from materializing the
whole zip. An author writes:

```text
for (k, limit) in zip_cycle(1..1_000_000, [10, 50, 100])
  order halton/100
```

Surface intent: a zip-cycle stream of one million `(k, limit)`
tuples (cycling the three-element `limit` list), then 100
Halton-permuted samples.

An order that enumerated its input before selecting would hold
all 1,000,000 tuples, before emitting the first, for a 100-tuple
output. R2 avoids that by two facts:
- `zip_cycle(c1, c2)` has **a closed-form index addressing
  function**: tuple at index i is `(c1[i mod |c1|],
  c2[i mod |c2|])`. The zip's index space is `0..L`, where `L` is
  the cycle length (`metadata::cycle_length`): the largest child
  count, or 0 when any child is empty.
- Halton over an index space of size N emits draws by
  computing `floor(N · halton_k(i))` for the i-th Halton
  point, keeping a position the first time it is drawn (§3.6).

So R2 generalizes to zip-with-Cycle: emit 100 Halton draws over
`0..1_000_000`, look each draw up against the zip's index
function. Working set: 100 positions. Both children are indexed
under the operand plan (§3.3): the range is read at `i` and the
`limit` list at `i mod 3`, so the zip buffers nothing and is not a
barrier. Per-pull cost: one position lookup and two modulo
operations.

Because R2 applies to whatever tree is compiled, `zip · order(halton)`
samples 100 tuples from a very large cycle without holding the
cycle's tuples. V4's per-strategy input-shape contract (§5)
admits the composition: Halton accepts any non-`None` `IndexFn`,
and `zip_cycle` publishes `IndexFn::Modular` per §10.7.

The same pattern extends to other strategies whose input
requirement Halton shares:
- `zip_strict(...) order halton/n` — index space is the common
  length (`IndexFn::Lockstep`); emit n Halton-indexed tuples.
- `zip_cycle(...) order shuffle/n` — emit n PRNG-shuffled
  indices, look up against the Modular index function.
- `zip_strict(...) order sobol/n` — same shape, Sobol generator.

Strategies that require a multi-axis `Lattice` (Extrema,
Shells, Diagonal, Antidiagonal, multi-axis Lhs) do not fire R2
over a zip — the zip's `IndexFn` is 1-D, and per §3.6 these
strategies in 1-D are *degenerate*. §5.8's warning surfaces at
parse, and the form compiles to a trivially-correct degenerate
output (e.g. Extrema over 1-D zip yields the first and last
tuples).

### 10.4 Worked example: halton over cartesian

The motivating case at the top of this section:

```text
for k in 1..1_000_000, limit in 1..1_000_000 order halton/30
```

After R2 fires:
1. PUSH_CLAUSE k, source `1..1_000_000`.
2. PUSH_CLAUSE limit, source `1..1_000_000`.
3. CARTESIAN(2) — produces an index-addressable stream of size
   10¹², with one cursor per axis.
4. ORDER_MATERIALIZE(Halton, 30), reading the cartesian's lattice
   through its `IndexFn`. Emit 30 Halton draws in
   `[0, 1_000_000) × [0, 1_000_000)`, look up each.
5. DISPENSE.

Working set: 30 draws + 2 cursors. The node is still a barrier,
since no tuple is emitted until the strategy has chosen the
indices, but its size is O(output), not O(input).

### 10.5 Worked example: filter distribution and per-axis pushdown

```text
for [
  for k in 1..1000, x in 1..1000,
  for k in 1..1000, x in 1001..2000,
]
where {k} > 500
```

After R4 (filter distributes over union):

```text
for [
  for k in 1..1000, x in 1..1000 where {k} > 500,
  for k in 1..1000, x in 1001..2000 where {k} > 500,
]
```

After R5 (the per-axis filter moves onto its axis in each cartesian):

```text
union(
  cartesian(filter(clause(k, 1..1000), "{k} > 500"), clause(x, 1..1000)),
  cartesian(filter(clause(k, 1..1000), "{k} > 500"), clause(x, 1001..2000)),
)
```

R5 wraps the axis the predicate constrains in a `filter`; it does not
rewrite the source, so the `k` clause is still `1..1000` and the text
grammar has no form for the result (a filter inside a body, §8.2.1).
What changes is where the predicate is evaluated: once per `k` value,
999 times in each member, where the filter as written evaluated it
once per tuple, 999 × 999 times. The tuples are the same and in the
same order. The price is memory: with a filter among its operands
each cartesian no longer reads them by position, so it caches the
999 values of `x`, a working set its op declares (§6.2, §9.3), where
the filter as written held nothing. That is the trade R5 declares
(§10.10.2).

**Under a non-`Lex` order the filter stays as written.** With `order
halton/50` after the `where`, neither rule fires (§10.2, "R4 and R5
keep a ranked filter as written"): the order ranks the survivors by
their positions in the filter's output, and moving the filter would
change those positions and so the tuples selected. The order then
buffers the filter's survivors and selects among them (§5 V5), which
is the cost the author chose by filtering before ordering. To sample
the narrowed space by index, the author writes the narrowed space:

```text
for [
  for k in 501..1000, x in 1..1000,
  for k in 501..1000, x in 1001..2000,
]
order halton/50
```

Here the union is `Concatenation { segment_sizes: [499_000, 499_000]
}`, R2 applies, and Halton draws 50 positions from it without
enumerating it. This and the filtered form select different tuples;
by N1 the optimizer never rewrites one into the other.

### 10.6 Optimizer contract

The optimizer is a thin loop over the **reducibility analyzer**
(§10.10): ask the analyzer for a `ReducibilityFinding` on the
current AST, apply the finding's witness if non-empty, repeat
until the empty finding comes back. Every rewrite decision is made
by the analyzer; the optimizer only drives the loop and
re-propagates metadata after each application.

The following diagram shows the optimizer loop and where the two
IR-compilation eligibilities, R1 and R2, apply (§10.10.5).

![The optimizer loop: canonicalize the validated AST with R0a and R0b, ask the reducibility analyzer for a rewrite, apply the witness and recompute metadata until no rewrite is found, then compile to IR applying R1 and R2](../diagrams/comprehension_forms-optimizer-loop.png)

The optimizer is a function `Ast → Ast` with these properties:

1. **Semantic-preserving.** For every input AST C, the rewritten
   AST C' produces the same dispense sequence per §7.
2. **Idempotent.** `optimize(optimize(C)) ≡ optimize(C)`.
3. **Decidable termination.** Every rewrite strictly decreases a
   well-founded measure, so the optimizer halts. The measure is the
   pair, compared first on its first element:
   - the multiset of the heights of the filters' inputs, compared
     as multisets are (a multiset decreases when elements are
     removed, or replaced by any number of smaller ones), where a
     clause has height 0 and any other node one more than its
     tallest child;
   - the AST node count.

   R4 and R5 add nodes, but they replace a filter over a union or a
   cartesian of height `h` by filters over the operands, each of
   height less than `h`, and leave the height of every node above
   unchanged or lower. R6 removes a filter. R0a removes a node (a
   filter, for I4) and R0b removes nodes, and neither raises a
   height. The working sets are not part of the measure: R0b and
   R5 can grow one (property 4), and neither can repeat on its own
   output, since the filters R5 leaves are lower and the cartesians
   R0b leaves are flat.
4. **Working sets stay declared.** Every working set of the
   rewritten tree's program is declared by its op and bounded per
   §9.3, as for any program. The rewrites reduce work, not memory:
   R1 and R2, which size an order's barrier by its output, apply
   at compilation whether or not the tree was optimized (§10.2),
   and R5 and R0b can add a working set, the cache of a cartesian
   (§6.2, §12 item 6). Such a rewrite declares the trade, with the
   cache's bound, and is made only when the compiler knows that
   bound (§10.10.2).
5. **No rejections.** The optimizer never rejects an AST; rules
   that don't apply are simply skipped. Validity is decided on the
   tree as written, before the optimizer runs (V1-V9 per §5);
   rejections happen there, and every rewrite keeps an accepted
   tree accepted.

Together, properties 1 and 4 mean the optimizer never changes the
dispense sequence, and whatever its output holds is declared.

Under property 5 the optimizer never reports an expression as
inefficient; it silently improves what it can and leaves the rest. Diagnostics about expressions
that compile but produce degenerate or surprising output (e.g.
Extrema over a 1-D zip) are §5.8's `ValidationWarning` channel,
not the optimizer's concern.

**The equivalence oracle.** For every implemented rewrite rule, the
unoptimized tree is the semantic oracle. Verification of a rule
compares, between the unoptimized and the rewritten tree:

- tuple count;
- tuple coordinate names and values;
- dispense order;
- termination or error class;
- deterministic strategy state where applicable.

For bounded discrete trees, exhaustive comparison is preferred.
Property-generated trees use bounded sources and stable seeds so a
failure reproduces exactly. Continuous or externally evaluated
sources are held to contract-level checks for cardinality,
integrability, indexing, and sampling preconditions; they are not
coerced into a discrete exhaustive oracle. A rule is part of the
optimizer only when it has a `RuleId`, a concrete module, an
equivalence precondition, and this verification.

### 10.7 Metadata algebra

The R-rules in §10.2 are guards over a small **metadata bundle**
attached to every well-formed AST node. The optimizer never
consults the AST for anything else (no global walks, no late-
binding callbacks, no analysis hooks). Metadata propagates
bottom-up as a monoid; each constructor's metadata is a total
function of its children's metadata and its own scalar
parameters.

#### 10.7.0 Timing — metadata is contextual, not statically-only

A source's metadata (cardinality, IndexFn) is **determined by
evaluating the source in a kernel context**, not by the AST in
isolation. The rules in §10.7.1–§10.7.5 below
specify *what* every constructor's metadata is; this section
specifies *when* it becomes knowable.

Sources are partitioned into three **eval classes**:

- **Statically evaluable**: `Literal { values }`,
  `IntRange { lo, hi, step }`, `ContinuousInterval { … }`,
  and any `Generator` whose expression references no name (a
  context-free call, §10.7.7). For these, evaluation succeeds with
  no kernel context — `source.evaluate(None)` returns
  `EvaluatedSource` — and the compile-time planner computes
  the full metadata bundle during parse / R0a–R6 optimization.
- **Context-required**: `WorkloadParamList { name }` and a
  `Generator` whose expression references a name (an outer
  coordinate, a parameter, a wire). For these,
  `source.evaluate(None)` returns `NeedsContext`; the runtime
  evaluator supplies a kernel context at evaluation time.
  The metadata becomes knowable then — same rules,
  later firing.
- **Distribution**: not enumerated until an enclosing
  `Order(_, sampling-strategy, Some(n))` discharges V8;
  evaluation is the sampling pass itself.

The propagation rules in §10.7.1–§10.7.5 are the same for all
three classes and describe what holds *once the source has been
evaluated*. For statically-evaluable sources that is compile time;
for context-required sources it is strategy-invocation time inside
the runtime evaluator.

**When a source is computed.** What the build can know, it refuses at
build. A compile evaluates once every source it can evaluate: a
statically evaluable source, and a context-required generator whose
names are all `const`s of the scope whose values are known when the
program is built (the constant-fold equivalent of `Static`). A source
whose evaluation fails is the compile's error (§10.7.7), on every
engine and provenance mode, for every form that builds a
comprehension: a `for` statement, a producer, a derivation, a `fold`
source, a tile's `@for` at any depth, and a comprehension in a module
body or a `for` body. A source that reads a wire, an input, an extern,
or an earlier axis is computed when the traversal opens, and fails
there.

**What is refused when.** The build's evaluation writes each operand
it knows as its literal (§3.1.5), so a value a node refuses, or one
the build folds and refuses (`10 / {k}` over `const k := 0`), is
refused at build, as above. A source computed while the program runs
builds its expression once, its operands wires of their types, and
then:

- what does not depend on an operand's value — a type a wire of the
  operand's type does not have (`fib({n} + -1)` over a `u64`), a
  division by a `0` the expression writes, a call's arguments — is
  refused when the expression is first built, at the first evaluation
  (or at build, where the build's probe of the element's type compiles
  the expression, as a `fold`'s list element and range bound are), and
  by every evaluation after it;
- a value a constant parameter of a node refuses, read there from an
  operand that moves (`clamp(5.0, {x}, 10.0)` at `x` 11), is refused by
  the evaluation that reads it, which builds the program for that
  value: `'clamp(5.0, 11.0, 10.0)' is refused: …`, as before;
- a value a node fails on at run time (`to_i64({n})` past `i64::MAX`)
  fails that evaluation alone, with `EmbeddingError::RunValue`,
  ``'to_i64(18446744073709551615)' could not be computed: …``, the
  expression shown with the values it read;
- a value a node answers None for at run time (a division by a `0`
  that reaches it, `10 / {n}` at `n` 0) is None, as the same expression
  is in a binding: a source whose value is None, and a range whose
  bound or step is None, yields nothing (none_semantics.md Rule 1), and
  a list element that is None is that element. The build refuses the
  same expression over a `const` 0.

Each refusal names the expression with each operand's value written in
place of its placeholder, under the clause, as the traversal's, the
fold's and the tile's errors always have.

**What is refused when, for a predicate.** A `where` predicate is
evaluated per tuple (§10.9.1), its arithmetic, calls and casts through
the language, and a predicate a program evaluates (a `fold`, a `for`
statement, a producer or a derivation either reads, a tile's `@for` at
any depth, in a module body or a `for` body) is built when the
comprehension is built, on the same terms as a source computed while
the program runs. Each expression of it is built once, its operands
(the tuple's elements and the scope's names it reads) inputs of their
wires' types, and kept with its kernel by the comprehension's owner
(the fold's program, the traversal, the tile's projection), which every
tuple and every evaluation after writes its operands into and pulls:

- a predicate that is no expression is refused when the comprehension
  is built (`ValidationError::PredicateSyntax`), and so is one that
  reads a name nothing binds (§5 V3), as before;
- an expression that calls an unknown node, or has a type error over
  its operands' types (`{i} + -1` over a `u64` element, refused as
  `i + -1` is in a binding), or a division by a `0` the expression
  writes (`{x} / 0`), is refused when the comprehension is built,
  naming the statement and the predicate, ``predicate `{i} + -1 > 0`:
  '{i} + -1' is refused: …``; where an operand's type is known only
  when it is read (an element of a string's tokens, a `dyn`), at the
  first tuple that reaches the expression;
- a value a constant parameter of a node refuses, read there from an
  operand (`clamp({x}, 0.0, {x})`), is refused by the tuple that reads
  it, which builds the program for that value, as for a source; the
  comprehension's error, `RuntimeError::FilterEval`, names the
  predicate and the expression with the values it read;
- a value a node fails on at run time fails that tuple's evaluation,
  and so the comprehension's, with `EmbeddingError::RunValue` inside
  `RuntimeError::FilterEval`;
- a value a node answers None for at run time (`10 / {i}` at `i` 0)
  makes the expression None, so the comparison or connective reading it
  is None and the tuple is not kept, as a tuple whose element is None
  is not (none_semantics.md Rule 1).

A host's evaluation of a comprehension (`evaluate_spec`, the
evaluators of `iteration::comprehension::runtime`, a coordinate stream)
writes each `u64`, `f64` and string operand of a predicate's
expression as its literal, as it does a source's, so it computes and
refuses what it did.

A statically-evaluable source whose evaluator returns
`NeedsContext` is a polydat bug, not a workload-author error.
A context-required source whose evaluator fails because
required context is missing surfaces as a runtime
evaluation error attributed to the clause.

#### 10.7.1 The bundle

```text
Metadata {
  cardinality:        CardinalityClass,   // §6.1
  index_addressable:  Option<IndexFn>,    // closed-form bijection 0..|c| → tuple
  natural_order:      NaturalOrder,       // how this node enumerates
  materialization:    Materialization,    // streaming or sized barrier
}

enum IndexFn {                            // closed-form addressing schemes only
  Lattice       { axis_sizes: Vec<u64> },             // cartesian (discrete)
  Lockstep      { length: u64 },                      // zip(Strict|Truncate)
  Modular       { axis_sizes: Vec<u64> },             // zip(Cycle)
  Concatenation { segment_sizes: Vec<u64> },          // union
  Continuous    { intervals: Vec<Interval>,           // cartesian-of-continuous (K-D box)
                  measure: ProductMeasure },          //   1-D scalar range when intervals.len() == 1
  Hybrid        { discrete_axes: Vec<u64>,            // mixed discrete × continuous cartesian
                  continuous_axes: Vec<Interval>,
                  measure: ProductMeasure },
}

struct Interval { lo: f64, hi: f64, lo_open: bool, hi_open: bool }

enum ProductMeasure {
  Uniform,                                 // Lebesgue measure on the box
  Named(MeasureName),                      // e.g. Normal, Exponential, Beta
  Product(Vec<ProductMeasure>),            // per-axis product of measures
}

enum NaturalOrder {
  Lex,                             // cartesian, clause, order(Lex,_)
  Lockstep,                        // zip
  Sequential,                      // union (operand 0 fully, then 1, ...)
  Strategy(StrategyName),          // order(non-Lex, _)
  PendingSampling,                 // continuous source, no sampling order yet
}

enum Materialization {
  Streaming,
  BoundedBarrier { working_set_size: u64 },
  UnboundedBarrier,                // invalid by V6
}
```

Every field is either a closed enum (capability bit) or a
closed-form numeric/symbolic descriptor. `IndexFn` is a typed
enum, never an opaque callback. `StrategyName` is the §3.6
named-strategy enum; adding a new strategy is a coordinated
type extension (§14), not an open registration point.
`PendingSampling` is the natural order of a continuous source
that is waiting for a sampling order, and V8 refuses to dispense
a source whose natural order is still `PendingSampling`.

#### 10.7.2 Propagation rules

One rule per constructor; constant-time per node; no rule can
fail or be partial.

`clause(name, source)`:
- cardinality: `source.cardinality`
- index_addressable:
  - `Some(Lattice { axis_sizes: [n] })` if source is `Bounded(n)`;
  - `Some(Continuous { intervals: [source.interval], measure: source.measure })` if source is `Continuous`;
  - `None` for `BoundedAtMost`, `Unbounded`, or `ContinuousAtMost` (filter destroys addressability uniformly)
- natural_order: `Lex` for discrete; `PendingSampling` for continuous (V8 requires an enclosing non-`Lex` sampling order with a finite truncation before dispense)
- materialization: `Streaming`

`cartesian(c1, ..., cN)`:
- cardinality: product per §6.1
- index_addressable:
  - **dependent sources** (§3.2 — clause N's source references
    clause M's variable for M < N): always `None`. The axis
    sizes are runtime-dependent on prior axes' values, so no
    compile-time closed-form bijection exists. The cartesian
    is still well-formed and dispenses correctly, but R2
    push-down cannot fire — non-Lex orderings over a dependent
    cartesian materialize naïvely.
  - all discrete + addressable + non-dependent: `Some(Lattice { axis_sizes: [c1.|c|, ..., cN.|c|] })`
  - all continuous + non-dependent: `Some(Continuous { intervals: ..., measure: Product([c1.measure, ..., cN.measure]) })`
  - mixed discrete + continuous + non-dependent: `Some(Hybrid { discrete_axes, continuous_axes, measure })`
  - any child not addressable: `None`
  - any child a zip or a union (`Lockstep`, `Modular`,
    `Concatenation`): `None`. Those are one-axis index spaces of their
    own and do not combine as axes of a lattice, so a non-`Lex` order
    over such a cartesian is refused under V4 ("no closed-form index
    function"), and the workaround is to order the zip or union
    first, whose output is a one-axis `Lattice`.
- natural_order: `Lex` for fully-discrete; `PendingSampling` when the combined cardinality is continuous or hybrid
- materialization: `Streaming`

Dependency detection happens at parse: the cartesian builder
walks each child's source expression for references to earlier
clauses' coordinate names. If any reference is found, the
cartesian is tagged `dependent` and the metadata propagation
short-circuits to `None`. This is the only place where
metadata propagation consults child-internal information beyond
their published metadata bundles — and it does so once at
construction, not in a guard predicate.

`zip(c1, ..., cN, mode)` (children must all be discrete per V7):
- cardinality: per §6.1
- index_addressable: `Some(Lockstep { length: |c| })` for Strict/Truncate and `Some(Modular { axis_sizes })` for Cycle, when every child is addressable and bounded; else `None`
- natural_order: `Lockstep`
- materialization: `Streaming` for Strict/Truncate. For Cycle, from the operand plan (§3.3, `metadata::cycle_operands`): `Streaming` when no child is buffered or a child is known to be empty (the zip then holds nothing), `BoundedBarrier { working_set_size: Σ buffered bounds }` when every buffered child has a bound, and `UnboundedBarrier` when one does not

`union(c1, ..., cN)` (children must all be discrete per V9):
- cardinality: sum per §6.1
- index_addressable: `Some(Concatenation { segment_sizes })` if every child is addressable; else `None`
- natural_order: `Sequential`
- materialization: `Streaming` (one child active at a time)

`filter(c, predicate)`:
- cardinality:
  - `c.cardinality == Bounded(n)` or `BoundedAtMost(n)` → `BoundedAtMost(n)`
  - `c.cardinality == Unbounded` → `Unbounded`
  - `c.cardinality == Continuous { intervals, measure }` or `ContinuousAtMost` → `ContinuousAtMost { intervals, measure_at_most: c.measure }`
- index_addressable: **`None`** — filter destroys the bijection; the surviving-tuple index isn't a closed-form function of the original index without predicate evaluation
- natural_order: inherited from `c`
- materialization: `c.materialization`

`order(c, Lex, t)`:
- cardinality: per §6.1
- index_addressable: inherited from `c` when `t` is `None` (Lex doesn't reshape the index space); under a truncation, `Some(Lattice { axis_sizes: [m] })` for `m` the order's count or bound when `c` is addressable, since the prefix is a selection of `c`'s positions (§3.6), and `None` otherwise
- natural_order: `Lex`
- materialization: `c.materialization` (counter wrapper at most)

`order(c, strategy, t)` with strategy ≠ Lex:
- cardinality: per §6.1 — note that `order(Continuous, sampling-strategy, Some(n))` produces `Bounded(n)` (V8's discharge mechanism: sampling materializes a continuous measure into n discrete points)
- index_addressable: `Some(Lattice { axis_sizes: [m] })` for `m` the order's count, or its bound when the count is at most `m`: the output is addressed through the order's selection, position `i` being the input's tuple at the `i`-th selected position (§3.6). A parent order selects from that one axis, and a parent cartesian, zip, or union addresses it as any other operand.
- natural_order: `Strategy(strategy_name)`
- materialization: over an addressable input, `BoundedBarrier { working_set_size: strategy_working_set(…) }` per §6.3's strategy-specific sizing: `n` for Halton, Sobol, Shuffle, ReverseLex, Diagonal, and Antidiagonal; `n · dim` for Lhs; the whole index space for Extrema and Shells, which rank it while selecting. Over an inner order, the addressable input is the inner order's one axis, so the outer order holds its own selection over it. For Continuous input + sampling strategy + `Some(n)`, the working set is O(n) — the n drawn sample points, not the (uncountable) input measure. Over an input with no `IndexFn` the order buffers its input: `BoundedBarrier { working_set_size: |c| }` when `c` has a bound, else `UnboundedBarrier`. Over a filter that bound is the filter's, the most survivors there can be (§5 V5).

**Counting by kind.** A count is one of three kinds: **exact**
(`Bounded(n)`), **at most** (`BoundedAtMost(n)`), or **unknown**
(`Unbounded`); at most zero is exactly zero. Each combinator combines
its operands' counts by kind through one rule, so it never claims more
than it knows:

| Constructor | Count |
|---|---|
| `cartesian` | exactly 0 when an operand is exactly empty; unknown when an operand is unknown; otherwise the product, exact when every operand is exact and at most otherwise |
| `zip(Truncate)` | exactly 0 when an operand is exactly empty; otherwise the least bound, exact when every operand is exact and at most otherwise, since an at-most or unknown operand may end before it; unknown only when no operand has a bound |
| `zip(Strict)` | an exact operand's count exactly, since every operand must match it or the zip fails; otherwise at most the least bound, or unknown |
| `zip(Cycle)` | exactly 0 when an operand is exactly empty; unknown when an operand is unknown; otherwise the longest bound, exact when every operand is exact and at most otherwise, since an at-most operand may be empty at open |
| `union` | unknown when an operand is unknown; otherwise the sum, exact when every operand is exact and at most otherwise |
| `filter` | at most its input's bound; exactly 0 over an exactly empty input |
| `order(c, s, n)` | `min(count, n)` of the same kind for a strategy that truncates by count; at most `c`'s bound for `extrema`, which keeps whole strata (`shells` truncates by count); over a continuous space, exactly `n` samples unless a filter or a discrete axis of inexact count may leave fewer, and at most the corners of the box for `extrema` |

So `cartesian(k in 1..10 where {k} > 3, c in ["a", "b"])` counts at
most 18 and yields 12. The metadata's count is a claim about every
evaluation: an exact count is what a traversal yields, and an at-most
count is never exceeded. A traversal's own length is what its
evaluation kept when it opened: `len()` on a `TraversalStream` over
that comprehension is 12, never the bound.

#### 10.7.3 Closure property

Every propagation rule terminates in O(N-arity) time per node
with no recursion beyond the bottom-up walk that built the
children. The whole algebra is a monoid: metadata composes
under constructor composition, and there is no metadata field
whose value depends on an analysis that might fail, time out,
or be partial.

A consequence: every guard the optimizer (§10.6's properties)
evaluates is decidable. Termination reduces to "each R-rule either
strictly decreases a well-founded measure of the tree or leaves the
AST unchanged"; the measure is §10.6 property 3's, read off the
tree's shape (the heights of the filters' inputs, then its node
count), not off its working sets, which a rewrite can grow.

#### 10.7.4 How each R-rule consults metadata

| Rule | Guard |
|---|---|
| R0a (identity elimination) | structural — match one of the I1–I5 shapes; safety from §4.2 identity axioms; metadata reread after firing |
| R0b (associativity flattening) | structural — `node.op ∈ {Union, Cartesian} && some child has the same op`; safety from A1, A2; metadata reread after firing |
| R1 (`order(Lex)` is a counter wrapper) | `node.op == Order(Lex, _) && child.natural_order == Lex` |
| R2 (push-down to `indexed_order`) | `node.op == Order(strategy, Some(n)) && child.index_addressable.is_some() && strategy.has_closed_form_for(child.index_addressable)` |
| R4 (filter distributes over union) | `node.op == Filter && child.op == Union` and no non-`Lex` order ranks the filter (§10.2) — structural; safety from D1 + V2 |
| R5 (per-axis filter pushdown) | `node.op == Filter && child.op == Cartesian` (structural), no non-`Lex` order ranks the filter, `PredicateInfo.factorization == PerAxis(_)` from the predicate analyzer (§10.9), and every per-axis sub-predicate total over its axis (§10.2), and the cache the rewritten cartesian declares bounded at compile time unless the cartesian declared it already (§10.10.2). Metadata is not consulted. |
| R6 (filter chain folding) | structural; safety from F1 |

R0a, R0b, R4 and R6 are structural patterns whose
safety is guaranteed by §4.2 identities or §7's equivalences.
R1 and R2 are pure metadata predicates. R5 is structural for
the AST shape (filter wrapping cartesian) and consults the
predicate analyzer (§10.9) for the factorization decision — no
metadata field is read.

#### 10.7.5 Non-goals (what stays OUT of metadata)

- **Predicate shape.** Whether `{a} == K` factorizes is a
  property of a Polydat expression, not of the comprehension AST.
  Predicate analysis lives in a separate analyzer (§10.9) and
  is consumed by R5; its results are never stored in node
  metadata.
- **Cost models.** Rules fire unconditionally per §10.2; there
  is no cost-comparison logic peeking into metadata to decide.
  If two rules apply, they apply in fixed priority order.
- **Source-evaluation timing.** Whether a clause's source is
  eager- or lazy-evaluated at runtime is the consumer's
  concern. Metadata records *declared* cardinality, not
  evaluation state.
- **User-defined extensions.** `IndexFn`, `NaturalOrder`,
  `Materialization`, and `StrategyName` are closed enums. New
  values are added as coordinated type extensions, not through
  registration points, which keeps the algebra closed.

#### 10.7.6 The `EvaluatedSource` contract

`EvaluatedSource` is a source's enumerated form: its values, their
count, and its addressing scheme. It is the only way the IR
interpreter, the strategies, and the V4 check read a source.
`SourceEval::evaluate(Option<&EvalContext<'_>>)` produces it: the
caller passes the scope in which the source's names resolve, or
`None` when there is no scope, and receives either the evaluated
source or an `EvalError` saying that a scope is needed or that
evaluation failed.

```text
struct EvaluatedSource {
  /// Concrete typed values the source dispenses, in
  /// declaration / enumeration order.
  values: Vec<Value>,

  /// How many values — `values.len()` for any
  /// successfully-evaluated discrete source; zero for an
  /// unsampled continuous source, whose `index_fn` is
  /// `Continuous` and which requires an enclosing sampler
  /// under V8.
  cardinality: u64,

  /// Closed-form addressing scheme — same enum as §10.7.1's
  /// IndexFn. For evaluated discrete sources this is
  /// always `Lattice { axis_sizes: [values.len()] }` at the
  /// clause level; combinators compose it per §10.7.2's
  /// rules.
  index_fn: IndexFn,
}

enum EvalError {
  /// Source's eval class is context-required, but
  /// evaluate(None) was called. Caller is expected to
  /// supply a kernel context.
  NeedsContext,
  /// Source evaluation against the provided context
  /// failed (interpolation error, eval_const_expr
  /// failure, unknown generator, etc.). `var`
  /// names the clause; `source` is the spec text or
  /// description; `message` carries the reason.
  EvalFailed { var: String, source: String, message: String },
}

struct EvalContext<'a> {
  var_name: &'a str,                 // the clause's element name, for messages
  scope: &'a dyn Lookup,             // where the source's names resolve
  prefix: &'a [(String, Value)],     // prior-axis bindings, in axis order
}

trait SourceEval {
  fn eval_class(&self) -> EvalClass;
  fn evaluate(&self, ctx: Option<&EvalContext<'_>>) -> Result<EvaluatedSource, EvalError>;
}

enum EvalClass { Static, ContextRequired, Distribution }
```

Calling `evaluate(None)` on a `Static` source always succeeds
(or surfaces a polydat bug). Calling `evaluate(None)` on a
`ContextRequired` source always returns `NeedsContext`, so the
result states whether context is needed. The runtime evaluator
supplies a context when needed.

`Distribution` sources (`Source::Distribution { … }`) evaluate
only inside the sampling discharge of an enclosing
`Order(_, sampling-strategy, Some(n))` — the strategy
produces n drawn points which become the EvaluatedSource's
`values`. Bare Distribution clauses (no enclosing sampler) are
V8-rejected at compile time.

#### 10.7.7 Context-free generators are flattened at compile

Whether a generator call can be evaluated before traversal is
decided by its **expression**, never by its name: flattening
consults no list of generator names, and the named generators of
§3.1.3 are flattened by the same rule as any other call. A call's
free names (`Source::referenced_names`: the parsed identifiers of
the expression and its `{name}` interpolation placeholders) decide
its eval class (§10.7.0). A call with no free names is
**context-free**; a call that references a coordinate the
comprehension binds, a parameter, or a wire is context-required.

The compile stage (`comprehension::flatten`, run by the `for`
lowering and by `CompiledComprehension::from_ast`) evaluates every
context-free generator once, in the empty scope
(`kernel::interp::NoScope`, charged to the program tree's ledger),
and rewrites its clause to the `Literal` of the values it produced.
Each value keeps its type in the literal: an integer that fits `i64`
is `LiteralValue::Int`, and a `u64` above `i64::MAX` is
`LiteralValue::UInt`, which the traversal binds as `U64` and a stream
dispenses as `TupleValue::U64`. From there the clause is `Bounded(n)` by construction, so V4 and
V6 fire at compile against the real shape, the same evaluation
the runtime would have repeated on every activation happens once,
and the values are what the traversal binds.

Two cases keep the call:

- a context-free call whose values have no literal form (a
  partition list, for one) keeps its expression and gains the
  evaluated count as its `cardinality_hint`, so its cardinality is
  exact while the runtime still evaluates it for the values;
- a context-free call that evaluates to nothing keeps its
  expression with a count of `0`, so the traversal's empty-clause
  policy decides, not a literal with nothing in it.

An integer range whose bounds are expressions (`0..(n + 0)`,
`0..to_i64(5)`) is evaluated by its bounds alone, as the traversal holds
it, and its clause becomes the `IntRange` of them, which binds the
values and the type the literal of them would; a range with a value past
`i64::MAX` keeps its expression and gains its count. No range is listed
at compile, so a range of any length costs its bounds.

A context-free call whose evaluation fails is the compile's error, in
the words the traversal would have reported it with, a
`RuntimeError::SourceEval` under the head of the form that builds the
comprehension: `for p in to_i64(18446744073709551615) { … }` is refused
with ``"`for p in to_i64(18446744073709551615)` at line 2, col 1:
for_each clause 'p in to_i64(18446744073709551615)':
'to_i64(18446744073709551615)' could not be computed at build: …"``, and
so are a failing range bound (`0..to_i64(18446744073709551615)`), a
failing list element (`[1, to_i64(18446744073709551615)]`), and a source
over a dataset that is not there (`matching_profiles('nope', '')`), each
with the evaluation's own class (expression_engine.md §6). A generator
or a placeholder (`{name}`) whose names all resolve in the scope the
flatten is given is evaluated the same way and refused the same way when
it fails. When it evaluates, it keeps its expression, since the
traversal types it by the wires it reads and evaluates it again when it
opens, and it gains the evaluated count as its `cardinality_hint` (a
placeholder as its `len_hint`), so its clause is a bounded axis of known
length and a non-`Lex` order over a cartesian of such clauses passes V4
and V6 at compile: `a in a_v, b in {b_v} order extrema/1` over
`const a_v := "1, 2"` and `const b_v := "x, y"` validates and dispenses
what `a in [1, 2], b in ["x", "y"] order extrema/1` does, on every
engine and in every provenance mode. A source the build cannot judge
gains no count.

**A count is the build's, the values are the traversal's.** The scope a
`for` lowering flattens in resolves only `const`s whose values are known
when the program is built, and those cannot change. A host that
flattens against a scope of its own (`flatten_static_sources(&comp,
&kernel)`, as a host validates a comprehension before it dispenses one)
resolves that scope's externs too, and a host can set an extern
(`Kernel::set_input`) after the flatten and before the traversal opens,
so the count the build evaluated may not be the count the traversal
finds. The count is therefore only what the validation judges the shape
by: whether the cartesian is an independent lattice of bounded discrete
axes, which every value of a list-valued source keeps. The traversal
evaluates each such source in the scope it opens in, and the strategy
selects from the axis lengths it then has (§10.7.8, V4 at strategy
invocation), never from the count. An extern set from `"1, 2"` to
`"1, 2, 3"` after validation is traversed as a lattice of three values,
with the corners and strata of that lattice, exactly as the literal
`[1, 2, 3]` is; nothing is frozen at build and no tuple set is selected
from a stale count. 0.17.0 rewrote such a source to the literal of the
values it had at build, which froze them.

A context-free call the compile cannot judge is left to the traversal,
whose error it is if that cannot evaluate it either: an expression that
compiles and does not fold (`EmbeddingError::LifecycleMismatch`), a call
of a function the compile's evaluator does not have, such as a function
the program defines, which a tile binds through its kernel
(`EmbeddingError::UnknownNode`), and a placeholder it cannot resolve. A
named generator (§3.1.3) that refuses its arguments, alone or nested in
another source call, is reported in the generator's own words as the
compile error of its statement (`flatten::first_refused_generator`). The
scope-less compile (`CompiledComprehension::from_ast`) refuses every
context-free call that fails, named generator or not, with
`SourceFailed`. A call that reads a coordinate, or a name the scope the
flatten is given does not resolve (in a `for` lowering, a wire, an input
or an extern), is untouched: its cardinality is `Unbounded` until the
traversal evaluates it in the scope that binds its names, exactly as
§10.7.0 describes.

#### 10.7.8 Strategy invocation contract

Strategies (§3.6) implement one selection method:

```text
enum Selection {
  Prefix(u64),                       // positions 0..n
  Reverse { total: u64, len: u64 },  // total-1, total-2, ..., len of them
  Positions(Vec<u64>),               // the chosen positions, in order
}

trait Strategy {
  fn name(&self) -> StrategyName;
  fn selects_from_shape(&self) -> bool;                     // O1
  fn accepts_input(&self, idx: Option<&IndexFn>) -> bool;   // V4
  fn has_closed_form_for(&self, idx: &IndexFn) -> bool;     // R2 eligibility
  fn select(&self, index_fn: &IndexFn, cardinality: u64,
            truncation: Option<u64>, seed: Option<u64>) -> Selection;
  fn select_surviving(&self, index_fn: &IndexFn, cardinality: u64,
            truncation: Option<u64>, seed: Option<u64>,
            survivors: &[u64]) -> Selection;                // V5
  fn apply(&self, input: &EvaluatedInput, truncation: Option<u64>) -> Vec<Tuple>;
}
```

`name` returns the strategy's identity. `selects_from_shape` reports
whether the strategy places tuples by their positions in the input's
index space rather than by the sequence they arrive in, which decides
whether it reads through an untruncated order under it (§7.4 O1).
`select_surviving` is the selection over a filter's input of which
only `survivors` (ascending positions) pass (§5 V5): a strategy that
truncates by count selects `n` positions, then twice as many, up to
the whole input, until `n` survivors are among them, and at the whole
input the survivors it did not reach follow in ascending order;
`Extrema` drops its empty strata and keeps whole strata of the rest.
`accepts_input` reports
whether the strategy accepts an input with the given addressing
scheme (the V4 check). `has_closed_form_for` reports whether the
strategy can select tuples directly from that addressing scheme
(R2 eligibility). `select` takes the input's shape, an optional
truncation, and the authored seed, and returns the positions the
strategy emits; it reads no tuple, and it is deterministic in its
arguments. `apply` is that selection looked up against an
`EvaluatedInput { tuples, cardinality, index_fn }` that holds its
tuples. An input with no `IndexFn` is selected as one axis of its
observed length. A zip or a union is one axis of its own enumeration
for the strategies that select by position (Lex, ReverseLex, Halton,
Sobol, Lhs, Shuffle). The strategies that read a lattice's geometry
(Extrema, Shells, Diagonal, Antidiagonal) require a cartesian input
and refuse a union ("requires a cartesian input; got union").

**§V4 enforcement timing.** V4 ("non-`Lex` strategies require
the input's `IndexFn` to be non-`None`") is decided by the compile
stage (`validate`, run by `from_ast` and by the `for` lowering) on
the tree as written, before any rewrite, and fires again at
strategy-invocation time against the `EvaluatedSource`. When the
sources are statically evaluable the static metadata is exact, and
a tree the compile stage accepts is never refused at invocation. A
context-required source is judged at compile time by what its text
declares, and the invocation-time check against its evaluated shape
is the authoritative one (§5, V4 enforcement timing). V4 is the
same axiom at both times; only the *when* changes.

#### 10.7.9 Rationale

The R-rules are pure pattern matches over metadata + AST
shape, with no global analysis, no out-of-tree consultations, and
no late-binding callbacks. Each rule strictly decreases the measure
of §10.6 property 3, and declares what it does to compute and to the
declared working sets in an admitted shape (§10.10.2).

The metadata algebra also serves as the **public introspection
surface** alongside the immutable IR (§9.1). A consumer asking
"is this comprehension index-addressable?" or "what is the
worst-case working set?" reads metadata, not IR. The two
surfaces together let external tooling reason about
comprehension cost without recompiling.

The eval-class partitioning (§10.7.0) plus compile-time flattening
(§10.7.7) keep the statically evaluable subset broad without
introducing a static / runtime semantic split. There is one
metadata algebra, run twice for context-required cases: once
optimistically at compile time and once definitively at strategy
invocation. The runtime run produces the same metadata bundle the
static path would have, with values the compile stage did not yet
know.

### 10.8 What the optimizer doesn't do

- It does NOT change the user-authored semantic. N1 holds:
  filter-then-order and order-then-filter remain distinct.
- It does NOT eagerly materialize sources. PUSH_CLAUSE stays
  a lazy stream producer per §9.1.
- It does NOT inline cross-AST sharing. The §8.3 derived-
  streamers case (`base`, `sampled`, `boundary`) compiles each
  AST independently; consumers never share evaluation state
  (§14.3), and the optimizer does not try to.
- It does NOT add new operators to the IR. The eight §9.1
  opcodes are sufficient; the optimizer's "indexed_halton"
  family is an `ORDER_MATERIALIZE` strategy parameterization,
  not a new opcode.
- It does NOT consult anything beyond the metadata bundle
  (§10.7) and the predicate analyzer's structured output (§10.9).
  No ad-hoc tree walks, no cross-cutting analyses inlined.

### 10.9 Predicate analyzer

R5 (per-axis filter pushdown) needs a structured view of the Polydat expression
that is `filter`'s predicate. The **predicate analyzer**
is the single component that provides that view. It is
specified separately from the metadata algebra (§10.7) because
predicates are Polydat expressions, not comprehension AST nodes —
they live in a different value space and deserve their own
analysis surface.

The analyzer takes one predicate's text and the coordinate names
of the comprehension it filters, `(&str, &CoordSet)`, and returns a
`PredicateInfo` describing the predicate's structure. R5 uses that
output. The whole-AST reducibility component that drives the
optimizer's rewrite loop is a separate analyzer specified in
§10.10; the two analyzers share the predicate-shape information but
have distinct inputs, outputs, and scopes.

This section specifies what the predicate analyzer accepts, what it
produces, and which properties it asserts.

#### 10.9.1 The predicate, its evaluation, and the analyzer's scope

A `filter` predicate is a boolean expression over the tuple's
elements, each written `{name}`. It parses with the language's one
precedence table ([polydat_grammar.md](polydat_grammar.md) §6.1,
§16.2) into one tree: `||`, `&&`, `!`, the six comparisons,
membership `{name} in [v1, v2, …]`, arithmetic, element references,
literals, and opaque expressions (a function call, a cast, a bitwise
operator). The traversal and every stream evaluate that tree the
same way (`predicate::CompiledPredicate`), per tuple:

- **Elements.** `{name}` is the value the tuple binds to `name`. A
  name the tuple does not bind resolves in the scope the traversal
  opens in, which captures it when it opens; a stream has none and
  refuses a predicate that reads a name that scope has when it compiles
  (`ValidationError::PredicateContextRequired`, §9.5.2). A name bound
  nowhere is refused at compile (§5 V3); an element bound to None, and
  a name of the scope that holds None, read None. A record member's
  path, `{rec.n}` or `{deep.inner.a}`, reads the wire its levels
  flatten to (`rec__n`), as the bare path does in a binding and the
  placeholder does in a source (§3.1.5): as an operand, inside an
  expression, over a record of the scope, a module's record parameter
  and the record of the scope around a `for` body, where the member
  reaches the body by its dotted name. A member the record lacks, or a
  base that is no record, is refused at compile, naming the record's
  members or what the base is; a tile's projection, whose predicate
  sees only its elements, refuses it as it refuses any outer name.
- **Literals.** Integers, floats, `true`, `false`, and quoted strings,
  `"us-east"` or `'us-east'`. A bare word is a name, never a string,
  as everywhere in the language (§3.1.4). A predicate has no names
  beside its elements, so a bare word is resolved nowhere (§5 V3):
  `{region} == us-east` reads the names `us` and `east`. The compile
  refuses it under every pragma, and the refusal says a string in a
  predicate is quoted, as in `"us"`.
- **Whole operands.** In an expression the evaluator interpolates
  (arithmetic, a call, a cast), a placeholder that is a whole operand
  is written as the value it reads, so a string argument is a string
  (§3.1.5): `regex_match({size}, "^1m$")` tests the string `size` is
  bound to, the same as `regex_match("{size}", "^1m$")`. A placeholder
  inside a quoted string, or part of a larger token, substitutes text.
- **None.** None propagates ([None Semantics](none_semantics.md)
  Rule 1). A comparison, a membership test, a negation, arithmetic, a
  call, or a cast that reads None is None; an expression the evaluator
  interpolates is None when it interpolates None, including the name a
  composed placeholder composes to, which is read after its leaves are
  written in (§5 V3). The predicate's
  value is None when the operand that decides it is None, and a
  predicate whose value is None keeps no tuple.
- **Connectives.** `&&` and `||` evaluate their operands left to
  right and stop at the first that decides the result, and at an
  operand that is None, which makes them None; `!` negates.
  A value's truth, where a connective or the predicate as a whole
  reads one, is the language's one truth rule
  ([polydat_grammar.md](polydat_grammar.md) §7.2), the rule of a tile
  branch and of `if(…)`, `&&` and `||` in a statement: `false`, a zero
  number of any width, `""`, `"0"`, `"false"`, and an empty byte
  string, JSON array, JSON object or vector are false, a JSON value is
  read as the value it holds (`null` is false), and every other value
  is true. An element and an expression are read as the whole value
  they are, so `where {s}` reads a string and `where {v}` a vector; a
  comparison stays a comparison, so `{s} == "0"` compares.
- **Comparisons.** Values compare as scalars. Integers and floats
  compare numerically with each other, strings with strings (ordered
  comparisons included), and booleans with booleans. A value is never
  equal to a value of another kind, so `==`, `!=`, and `in` across
  kinds are false, true, and false rather than errors; ordering values
  of different kinds is an error naming both. A NaN is unordered: no
  ordering comparison with it holds.
- **Everything else.** Arithmetic, a call, a cast, or a bitwise
  operator is evaluated as a Polydat expression under the language's
  own rules ([polydat_grammar.md](polydat_grammar.md) §6.2), charged to
  the scope's ledger, each whole-operand placeholder bound to the value
  it reads (§3.1.5). Its text is bound once, when the predicate is
  parsed, where every placeholder in it is a whole operand naming one
  name, so a tuple only looks up those names. In a predicate a program
  evaluates, each operand is an input of its type, and the expression
  is built once, when the comprehension is built, and kept with its
  kernel across tuples and evaluations; a host's evaluation writes a
  `u64`, an `f64` and a string as its literal (§10.7.0, "What is
  refused when, for a predicate"). A predicate the tree grammar does
  not accept is evaluated whole the same way.
- **Result.** A tuple passes when the predicate's value is true. An
  evaluation that fails is the comprehension's error,
  `RuntimeError::FilterEval`, naming the predicate.

| Predicate | Tuple | Result |
|---|---|---|
| `{w} != 2` | `w = "s0"` | true |
| `{w} > 2` | `w = "s0"` | error: cannot order `"s0"` and `2` |
| `{w} == 2 && {w} > 2` | `w = "s0"` | false; `{w} > 2` is never evaluated |
| `!{done} \|\| {retry}` | `done = true, retry = false` | false |
| `{k} > {zz}`, `zz` bound nowhere | `k = 1` | None; the tuple is not kept |
| `{k} == 1 \|\| {k} > {zz}` | `k = 1` | true; `{zz}` is never read |
| `{k} == 1 \|\| {k} > {zz}` | `k = 2` | None; the tuple is not kept |

Each construct of the predicate in a traversal: `!`, `||`, `&&`,
arithmetic, `%`, the comparisons, membership with a hex literal, a
single-quoted string, a call reading a scope's string as a whole
operand, a bitwise operator, and an element read for its truth:

```polydat compile
input cycle: u64
extern size: str = "1m"
for k in 1..10, done in true, false where !{done} || {k} * 2 + 1 > 3 && {k} % 3 != 0 {
    a := hash(k)
}
for k in 1..10, region in ["us-east", "eu-west"] where {k} in [1, 0x2, 5] || {region} == 'eu-west' {
    b := hash(k)
}
for k in 1..10 where regex_match({size}, "^1m$") && f64_add({k}, 0.5) > 2 && ({k} & 1) == 1 {
    c := hash(k)
}
for k in 1..10, region in ["us-east", ""] where {region} {
    d := hash(k)
}
```

A bare word, refused under every pragma:

```text
for k in 1..10, region in ["us-east", "eu-west"] where {region} == us-east { … }   # V3: `east` read by predicate `{region} == us-east`, `us` read by predicate `{region} == us-east` are bound neither by the comprehension nor by the scope it is evaluated in; a bare word in a predicate is a name, which nothing supplies: a string in a predicate is quoted, as in `"east"`, and a scope's name is read as `{east}`
```

A predicate is **total** over tuples whose elements have known kinds
when no evaluation of it can fail; R5 moves only total predicates
(§10.2), and reads totality off this tree.

The analyzer wraps the same tree.

**In scope:**

- Polydat boolean expressions used as `filter` predicates.
- Coordinate references `{name}` where `name` is a coordinate
  produced by the wrapped comprehension's tuple shape.
- Constants, named Polydat kernel inputs (bound at scope-init),
  arithmetic and comparison operators, boolean combinators
  (`&&`, `||`, `!`), and the small fixed set of Polydat builtins
  that produce deterministic scalar values.

**Out of scope:**

- Non-deterministic function spellings. A fixed conservative name
  scan marks `Determinism::Opaque`; no R-rule that requires
  determinism fires. The predicate still evaluates per tuple at
  runtime.
- Cross-tuple state and side-effecting expression shapes. They are
  outside the recognizer catalog and therefore receive an opaque
  factorization.
- **Continuous-coord predicates.** Any predicate whose `coords`
  set includes one or more continuous-cardinality axes is
  marked `Opaque` with `OpaqueReason::Continuous` (see §10.9.3).
  Continuous-space predicate analysis is outside the analyzer
  contract. The predicate still runs correctly per sample at runtime;
  only the optimizer skips push-down rules whose correctness
  would depend on continuous-aware factorization.

#### 10.9.2 What the analyzer wraps

The analyzer is invoked as a function:

```text
analyze(predicate: &str, coords: &CoordSet) -> PredicateInfo
```

`coords` is the coordinate name set of the comprehension the
predicate filters (e.g. `{k, limit}` for a two-axis cartesian).
The set is built from the comprehension (`CoordSet::of`): each
name is classified discrete or continuous by the clause that binds
it, wherever the clause sits in the tree. The analyzer never sees
the full comprehension AST — only its coordinate name set. This isolation is intentional: the
analyzer's job is "what does this expression say *about these
names*?", not "what does this expression do in context?"

`PredicateInfo` is a pure data record with the assertions
below. It is the only predicate-shape artifact R5 reads.

#### 10.9.3 Assertable properties

For every predicate the analyzer wraps, `PredicateInfo` contains:

```text
PredicateInfo {
  factorization:      Factorization,
  monotonicity:       PerAxisMap<Monotonicity>,
  range_constraint:   PerAxisMap<RangeConstraint>,
  determinism:        Determinism,
  coords_referenced:  Vec<String>,
}

enum Factorization {
  PerAxis(PerAxisMap<String>),       // p ≡ p1({a}) && p2({b}) && ...
  Conjunctive(Vec<String>),          // p ≡ q1 && q2 && ... where each qi may still cross-cut
  Disjunctive(Vec<String>),          // p ≡ q1 || q2 || ...
  Opaque(OpaqueReason),              // analyzer can't structurally decompose
}

enum OpaqueReason {
  UnknownPattern,                    // shape not in §10.9.5 recognizer catalog
  NonDeterministic,                  // compatibility enum value; not emitted
  CrossTupleState,                   // compatibility enum value; not emitted
  SideEffecting,                     // compatibility enum value; not emitted
  Continuous,                        // predicate references continuous-cardinality coord(s)
}

enum Monotonicity {
  Increasing,                        // larger axis value → predicate stays true once true
  Decreasing,                        // larger axis value → predicate stays true once true going down
  None,
}

enum RangeConstraint {
    Bounded {
      lo: Option<ConstValue>,
      hi: Option<ConstValue>,
      lo_inclusive: bool,
      hi_inclusive: bool,
    },
    Discrete(Vec<ConstValue>),          // p ≡ {a} ∈ {1, 7, 42}
  None,
}

enum Determinism {
  Deterministic,                     // same coords → same boolean, always
  Opaque,                            // any of the out-of-scope conditions
}
```

The five properties are independent assertions — a predicate
may have `PerAxis` factorization but no monotonicity, or have
strong monotonicity on each axis but be `Opaque` overall (e.g.
`{a} < f({b})` where `f` is a non-trivial Polydat kernel call).

#### 10.9.4 Goals and correctness contract

The analyzer is a function `(&str, &CoordSet) -> PredicateInfo`
with these properties:

1. **Sound.** Every assertion in `PredicateInfo` is *true* of
   the predicate. If `factorization` says `PerAxis(p1, p2)`,
   then for every tuple `(a, b)` the original predicate
   evaluates to exactly `p1(a) && p2(b)`. R5 depends on
   soundness: the optimizer rewrites based on asserted facts and
   would emit incorrect output if any assertion were false.
2. **Conservatively incomplete.** The analyzer is allowed (and
   expected) to under-report. A predicate that *is*
   factorizable but uses an expression the analyzer doesn't
   recognize may return `Opaque`. Missing an optimization is
   acceptable; asserting a false property is not.
3. **Total.** Every well-formed Polydat boolean expression produces
   a `PredicateInfo`. The trivial bundle (everything `None` /
   `Opaque`) is the worst case but never a failure.
4. **Deterministic.** Same `(predicate, coords)` always
   produces the same `PredicateInfo`. The analyzer is itself
   referentially transparent.
5. **Bounded syntactic analysis.** The analyzer applies its fixed
   recognizer catalog to predicate text. It performs no fixed-point
   iteration, SMT solving, compilation, evaluation, or rewriting.

Property 1 (soundness) is verified over deterministic random
tuples: each recognized equality, inequality, range,
set-membership, and disjoint-axis conjunction claim is compared with
direct evaluation, and cross-axis and unknown shapes are checked for
conservative non-factorization.

Property 2 (conservative incompleteness) keeps the analyzer
simple and the metadata algebra closed. Anything the analyzer can't structurally
recognize is `Opaque`; nothing falls back to "run the predicate
to see what happens."

#### 10.9.5 Recognized patterns

The analyzer recognizes the fixed catalog below. Any addition
is a specification and implementation change with soundness
tests; there is no runtime registration surface.

| Pattern | Factorization | Monotonicity | Range |
|---|---|---|---|
| `{a} OP K` for OP ∈ {==, !=, <, <=, >, >=}, `K` a literal the analyzer holds exactly (an integer within `i64`, a float, a string, `true` or `false`) | `PerAxis({a}: <the comparison as written>)` | direction-of-OP on `a` | bounded for `<`/`<=`/`>`/`>=`; discrete for `==` |
| `{a} OP {b}` (cross-axis) | `Conjunctive([self])` | None | None |
| `p1 && p2` recursively | factorization of children, joined by coord-disjointness | a direction on an axis only where every conjunct that reads the axis reports that direction; `None` where they conflict, and where a conjunct reads the axis without being monotone in it (`!=`, `in`, a cross-axis or opaque conjunct): `{a} > 3 && {a} != 7` is not increasing in `a` | per-axis intersection |
| `p1 \|\| p2` recursively | `Disjunctive(children)` if each is `Conjunctive`/`PerAxis`; else `Opaque` | no claim | for an axis every disjunct constrains, the union of their ranges (two discrete sets merge; any other pairing is `None`); no claim for an axis some disjunct leaves free, since that disjunct admits any value of it |
| `!p` | `PerAxis({a}: <the negation as written>)` when `p` is per-axis over one axis; trivially false, `Conjunctive([<the negation as written>])`, when `p` is trivially true (`!true` keeps no tuple); `Opaque` otherwise, since the negation of a conjunction over several axes is a disjunction and not per-axis | inverted direction | no claim: the complement of a range is not one range |
| `K1 <= {a} && {a} <= K2` | `PerAxis({a}: ({a} >= K1) && ({a} <= K2))` (folded onto one axis) | `None` | `Bounded { lo: K1, hi: K2, lo_inclusive: true, hi_inclusive: true }` |
| `{a} in [K1, K2, K3]` (Polydat `in` form), each `K` held exactly | `PerAxis({a}: <the membership as written>)` | None | `Discrete([K1, K2, K3])` |
| `true` (the literal, lowercase) | `PerAxis` with no axis | no claim | no claim |
| `false` (the literal, lowercase) | `Conjunctive(["false"])` | no claim | no claim |

Each pattern of the catalog as a traversal's predicate:

```polydat compile
input cycle: u64
for a in 1..10, b in 1..10 where {a} >= 3 && {b} < 7 {
    p1 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where {a} > {b} {
    p2 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where {a} == 1 || {b} != 2 {
    p3 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where !({a} <= 4) {
    p4 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where 2 <= {a} && {a} <= 5 {
    p5 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where {a} in [1, 7, 9] {
    p6 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where true {
    p7 := u64_add(a, b)
}
for a in 1..10, b in 1..10 where false {
    p8 := u64_add(a, b)
}
```

The patterns are matched on the predicate's parsed tree, the one
the runtime evaluates (§10.9.1), never on a second reading of its
text. A literal is what the predicate grammar reads it as: only
lowercase `true` and `false` are literals, and `TRUE` or `True` is a
bare name, which reads None, so it is opaque and never dropped as
trivially true. Every sub-predicate a `PerAxis` entry carries, and so
every filter R5 moves, is the text the author wrote for it (joined
with `&&` where two conjuncts fall on one axis), never one rebuilt
from a parsed value, and a literal the analyzer cannot hold exactly,
an integer past `i64` (which the grammar holds as `i128`), leaves the
pattern unrecognized rather than rounded. Text the predicate grammar
does not parse is opaque.

Patterns not in the catalog return `Opaque` (or partial
factorization where safe). Examples: predicates that call
user-defined Polydat kernels, predicates over computed coordinates
that haven't been simplified, predicates with `if(...)`
branches.

#### 10.9.6 What R5 does with `PredicateInfo`

R5's full guard, expanded:

```text
fire R5 on filter(cartesian(c1, ..., cN), predicate) iff
    let info = analyze(predicate, coords_of(cartesian));
    info.factorization matches PerAxis(per_axis_preds) &&
    every per-axis predicate is total over its axis's values (§10.2) &&
    every child after the first one a predicate moves into cannot fail &&
    the rewritten cartesian's cache has a bound known at compile time,
        or the cartesian cached as much already (§10.10.2)
```

A moved filter may empty the child it wraps, and the product then
never evaluates the children after it, which the filter as written,
over the whole product, does; their failure is part of the outcome
(§10.6), so R5 moves nothing in front of a child that can fail. A child
cannot fail when its sources are values the text holds (a literal list,
an integer range, a continuous interval or measure), every filter in it
is total, and it holds no strict zip and no order.

When R5 fires, each per-axis predicate becomes a `filter` node
wrapping its child, and the outer filter disappears:

```text
filter(cartesian(c1, ..., cN), p) →
    cartesian(c1, ..., filter(ci, per_axis_preds[name_of(ci)]), ..., cN)
```

R5 fires for `PerAxis` and for nothing else. If `factorization` is
`Conjunctive`, `Opaque` or `Disjunctive`, R5 does not fire: there is
no partial pushdown of the conjuncts that are per-axis on their own. The
predicate stays at the outer filter and runs per-tuple as
before. This is the "conservatively incomplete" path: correct,
but no working-set shrinkage.

#### 10.9.7 Analyzer boundary

`RangeConstraint` and `Monotonicity` are facts exposed for
diagnostics and the implemented optimizer rules. They do not
authorize source-range narrowing, literal-set substitution, or
monotonic short-circuit rewrites. Those transformations are not
members of the optimizer catalog.

#### 10.9.8 What the predicate analyzer is NOT (per-predicate scope)

- **Not an SMT solver.** No symbolic reasoning, no quantifier
  handling, no inequality chains beyond the recognizer
  patterns. Workloads needing that complexity should restate
  the comprehension explicitly (split into per-sub-space
  unions).
- **Not a constant folder.** The analyzer sees predicate text and
  recognizes literal operands only. It does not invoke Polydat
  compilation or evaluation.
- **Not coupled to the comprehension AST** at the per-
  predicate layer. The §10.9.1–§10.9.7 surface operates on
  `(&str, &CoordSet)` only; the comprehension's structure is
  the reducibility analyzer's concern (§10.10).
- **Not extensible by callback.** Recognizer patterns live in
  a closed Rust enum, mirroring §10.7's design discipline for
  the metadata algebra. A workload that needs a new pattern
  upstreams a recognizer; it doesn't register one at runtime.

### 10.10 Reducibility analyzer

The reducibility analyzer is the second analyzer in §10's
toolchain, distinct from §10.9's predicate analyzer. It operates
on whole AST nodes (not predicates), takes the metadata bundle
(§10.7) as its primary input, and produces the
`ReducibilityFinding` values that drive the optimizer's rewrite
loop (§10.6).

The two analyzers share information — the reducibility analyzer
consults the predicate analyzer's `PredicateInfo` when its rules
need predicate-shape facts (R5 is the current case) — but their
scopes are disjoint: the predicate analyzer never sees AST
context, and the reducibility analyzer never inspects a
predicate's internals.

The reducibility analyzer decides one question for any AST `C`:

> Given `C` and the propagated metadata `M(C)` (per §10.7),
> does there exist an AST `C'` — built from the six §3
> constructors — such that `C'` produces the same dispense
> sequence as `C` and costs less in compute order, memory order,
> or both, or less compute for a working set declared with a bound
> known at compile time, or leaves the form another rule acts on
> (§10.10.2)?

If yes, the analyzer returns a `ReducibilityFinding` containing
the witness `C'` and the delta it declares. If no, it
returns the empty finding. The optimizer (§10.6) is a thin loop
that asks the analyzer for findings on the current AST, applies
the first finding, and re-asks until the empty finding comes
back.

#### 10.10.1 Inputs

```text
analyze_reducibility(ast: &Comprehension) -> ReducibilityFinding

struct ReducibilityFinding {
  reduction: Option<Reduction>,     // None is the empty finding
  rule: Option<RuleId>,             // which rule fired
  improvement: ComplexityDelta,     // what the witness costs against `ast`
}
```

- `ast`: the AST node under consideration (and, recursively, its
  children).
- The metadata bundle for `ast`, propagated per §10.7, is read
  through `ast.metadata()`. The analyzer reads it exhaustively
  but **never reads `ast` beyond what metadata surfaces** —
  that is, no peeking into Polydat expression internals,
  source-expression internals, or any field of `ast` that
  §10.7's propagation rules did not publish into metadata. For
  predicate-shape facts the analyzer consults the predicate
  analyzer (§10.9) and treats
  the returned `PredicateInfo` as part of its input.

This restriction keeps the reducibility analysis closed over the
metadata algebra: any property that influences
reducibility decisions must be surfaced into metadata or
`PredicateInfo` first. New reducibility rules don't get an
escape hatch into AST internals.

#### 10.10.2 Output

```text
ReducibilityFinding {
  reduction:   Option<Reduction>,
  improvement: ComplexityDelta,
}

enum Reduction {
  Replace { with: Ast },                    // C → C', whole-tree swap
  Rewrite { rule: RuleId, witness: Ast },   // tagged with R-rule
}

struct ComplexityDelta {          // fields private; built by its constructors
  compute_order: Ordering,        // Less or Equal: no rule costs more compute
  memory:        MemoryChange,    // Less, Equal, or Declared { bound }
  structural:    bool,            // set by ComplexityDelta::structural
  rationale:     &'static str,
}

enum MemoryChange {
  Less,                    // less is declared
  Equal,                   // no more is declared
  Declared { bound: u64 }, // a working set grows, to at most `bound` tuples
}
```

A delta states the worst case over the trees its rule fires on,
measured in the working sets the compiled program declares (§9.3).
`ComplexityDelta::admission` admits a non-empty finding in one of
three shapes, and the optimizer makes no rewrite whose delta it does
not admit:

1. **Improvement.** Strictly less on one dimension and no more on
   the other.
2. **Declared trade.** Strictly less compute, and more memory where
   the growth is a working set an op of the rewritten program
   declares, with a bound the compiler derives from the source
   cardinalities: the rule every working set follows (§9.3, §9.4
   item 2). `MemoryChange::Declared` carries that bound, and there
   is no variant for a growth whose bound is known only when the
   program runs, so no rule can declare one: a rule whose rewrite
   would make one does not fire. R5 and R0b trade this way (§10.10.3).
3. **Structural.** Equal on both dimensions, for the form the
   rewrite leaves: R4 leaves a filter over each member of a union,
   which R5 and R6 act on. Such a rewrite cannot loop, because every
   rewrite decreases the measure of §10.6 property 3.

The empty finding carries `ComplexityDelta::equal()`, which is none
of these.

The `witness` field holds the replacement AST. The
optimizer applies it directly; there is no separate "compile
the finding" step. Because its output is an AST, not an IR
fragment, the analyzer runs **before stack-machine
materialization**.

#### 10.10.3 The reducibility catalog

The R-rules in §10.2 are the **closed reducibility catalog**.
Each rule, when its guard fires, is the analyzer
producing a `ReducibilityFinding` whose `Reduction::Rewrite`
points to the rule's identity and whose `witness` is the
rewritten AST. Identifiers R8–R10 have no rewrite semantics and
MUST NOT be emitted as findings.

The delta each rule declares, the worst case over the trees it fires
on (memory is what the compiled program declares, §9.3):

| Rule | Compute Δ | Memory Δ | Admitted as | Why |
|---|---|---|---|---|
| R0a (identity elimination) | Less | Equal | Improvement | Drops an operator that passes every tuple through, a stage per pull. Dropping a filter (I4) or a singleton zip can let a cartesian above read by position, which declares less |
| R0b (associativity flattening) | Less | Less, Equal, or Declared | Improvement, or declared trade | One n-ary stream replaces nested ones, a stage less per pull. The flat cartesian caches every operand after its first when one is not addressed by position: flattening `cartesian(cartesian(a, b), filter(c))` caches `b` as well as `c` (a trade bounded by their counts), and flattening `cartesian(filter(a), cartesian(b, c))` caches `b` and `c` where the nested form cached their product (less). The rule states which for the tree it rewrites |
| R1 (`order(Lex)` → counter) | — | — | not a finding | A compilation eligibility, applied to every compiled tree (§10.2) |
| R2 (push-down to `indexed_order`) | — | — | not a finding | A compilation eligibility, applied to every compiled tree (§10.2) |
| R3 (Lex/filter commute) | — | — | retired | Never fired: R0a's I5 drops every untruncated `Lex` order, its shape included, first |
| R4 (filter distributes over union) | Equal | Equal | Structural | Every tuple is still tested once, by one filter stage; each member's filter is a form R5 (a member that is a cartesian) and R6 (a member that is a filter) act on |
| R5 (per-axis filter pushdown) | Less | Equal or Declared | Improvement, or declared trade | Each pushed predicate is tested once per value of its axis, not once per tuple. The cartesian then caches every operand after its first, bounded by the sum of their counts: a working set the filter as written did not hold when the cartesian read by position, and none it did not hold already when it cached them. R5 states which for the tree it rewrites, and does not fire where the cache would have no bound known at compile time |
| R6 (filter chain folding) | Less | Equal | Improvement | One filter stage per tuple instead of two, testing the same predicates (`&&` stops at the first false operand) |
| R7 (order chain folding) | — | — | retired | Changed neither cost: the evaluation and V4 already read through the untruncated inner order (§7.4 O1, `shape_input`) |

A cartesian that reads by position has every operand bounded
(§6.2), so the cache R5 and R0b can add always has a bound; the
refusal to trade without one guards the compiler's shapes, not a
case they produce.

R0a and R0b are the canonicalization rules; they always strictly
decrease AST node count. They belong in the catalog because
downstream rules' guards are expressed against the canonical form.
R4 moves a filter toward the members whose shape R5 and R6 read. A
rewrite that is `Equal` in both columns
is admitted only as structural (§10.10.2); every rewrite strictly
decreases the measure of §10.6 property 3, so none loops.

§5.8's degenerate-composition catalog overlaps with R0a: every
"singleton variant" entry in §5.8 (`zip([c], _)`,
`cartesian(c)`, `union(c)`) is a form
that R0a elides at the optimizer. §5.8 reports the warning at
parse so the author sees the redundancy in the source; R0a
ensures the runtime never pays for it. The two layers are
complementary: the warning informs the author, and the rewrite
removes the redundancy from the IR.

#### 10.10.4 Correctness contract

For every `ReducibilityFinding` the analyzer returns:

1. **Dispense-sequence preserving (§9.2).** The witness AST
   `C'` produces the identical tuple sequence as `C` when
   compiled to IR and executed. This is enforced by:
   - For catalog rules: each R-rule is an instance of a §7
     equivalence (A/I/F/D/O/N axioms), which is itself
     defined as dispense-sequence-preserving.
   - For the catalog as a whole: a property-based test that
     generates random ASTs, applies a non-empty finding,
     compiles both sides, and asserts identical dispense
     sequences over a configurable tuple prefix.
2. **Admitted.** `improvement` is one of the three shapes
   §10.10.2 admits: an improvement (one dimension strictly Less, the
   other no more), a declared trade (less compute for a working set
   declared with a bound known at compile time), or a structural
   rewrite. No other finding is produced.
3. **Metadata-closed.** The analyzer's decision uses only
   `c`'s shape (operator + children's recursive shapes),
   `m`'s fields, and `PredicateInfo` for any contained
   predicate. No reads of AST internals; no consultation of
   runtime state, evaluation environment, or kernel internals
   beyond what metadata published.
4. **Pre-materialization.** The analyzer runs on the AST,
   not on the IR. The IR is the *result* of applying the
   findings followed by compilation (§9.1). This ordering is
   required: rewriting an AST is cheap and structural;
   rewriting an IR after compilation would require re-running
   the metadata propagation through a different formalism.
5. **Total and terminating.** Every well-formed AST produces
   a `ReducibilityFinding`; the empty finding is the worst
   case but never a failure. The analyzer's per-AST work is
   bounded by node count × catalog size. The optimizer's
   loop terminates by §10.6 property 3 (each applied finding
   strictly decreases the measure stated there).

#### 10.10.5 Composing findings across the AST

The analyzer is invoked at every AST node during a bottom-up
walk; it emits findings local to that node (with the rest of
the AST as context via metadata). The optimizer applies
AST findings in fixed priority order at each node: **R0a → R0b →
R4 → R5 → R6**. The walk is bottom-up, so a finding in a child is
applied before any rule is tried at its parent: a child's R4 to R6 can
therefore precede the parent's R0a and R0b, and the loop repeats until
no node has a finding. The priority puts each node into canonical
form so the structural guards on R1 – R6 don't have to
enumerate identity-equivalent variants. After applying any
finding, the optimizer re-propagates metadata (or, equivalently,
recomputes `m` for the affected subtree) and re-asks the
analyzer until the empty finding comes back. IR compilation
then applies R1/R2 from the final metadata.

The order matters for confluence but not for correctness: each
individual finding is dispense-sequence-preserving, so any
sequence of findings is also dispense-sequence-preserving by
composition. Different application orders may reach different
fixed points (different `C'` results), but every reached fixed
point is sound, and each step to it was admitted (§10.10.2).

The optimizer's idempotence (§10.6 property 2) follows: re-running
the analyzer on a fixed point produces the empty finding (no
admitted rewrite available), so `optimize(optimize(C)) ≡
optimize(C)`.

#### 10.10.6 What the reducibility analyzer is NOT

- **Not a cost-comparison engine over IR variants.** It does
  not compile two ASTs to IR and compare. It compares
  asymptotic complexity using the closed-form bounds the
  metadata algebra already published. Numeric cost estimation
  is downstream (potentially in tooling that consumes the
  immutable IR per §9.1) and never feeds back into
  reducibility decisions.
- **Not an AST synthesizer.** It does not invent new ASTs from
  whole cloth. Every witness is the application of a catalog
  rule whose rewrite shape is published in §10.2. If a
  reduction is possible but not in the catalog, the analyzer
  returns the empty finding. No ad-hoc synthesis occurs at
  runtime.
- **Not a recipient of runtime feedback.** It does not adapt
  based on observed dispense behavior, source values, or
  predicate selectivity. The findings are static facts about
  the AST under the metadata algebra; they are valid at
  compile time without any runtime probing.

---

## 11. Examples gallery

Each example shows the surface form, the desugared AST, and
notable properties (cardinality, footprint, validity hits). Each
surface form that the text grammar writes is followed by a program
that traverses it.

### 11.1 Single Cartesian

```text
for k in 1..=10, profile in {profiles}
```

```polydat compile
input cycle: u64
extern profiles: str = "small, large"
for k in 1..=10, profile in {profiles} {
    x := hash(k)
}
```

AST: `cartesian(clause(k, 1..=10), clause(profile, {profiles}))`

- Cardinality: `Bounded(10 × len(profiles))`.
- Footprint: O(1) per cursor (sources stream per §3.1); the
  cartesian holds two cursors and one in-flight output tuple.
  Total per-pull steady state: O(1). No materialization
  barriers in the AST.
- IR: two `PUSH_CLAUSE` + `CARTESIAN(2)` + `DISPENSE`.
- Metadata: `cardinality = Bounded(10 × len(profiles))`;
  `index_addressable = Some(Lattice { axis_sizes: [10,
  len(profiles)] })`; `natural_order = Lex`;
  `materialization = Streaming`.

### 11.2 Cartesian with filter and order

```text
for k in 1..100, limit in 1..100
  where {k} * {limit} <= 1000
  order extrema/1
```

```polydat compile
input cycle: u64
for k in 1..100, limit in 1..100 where {k} * {limit} <= 1000 order extrema/1 {
    x := u64_add(k, limit)
}
```

AST: `order(filter(cartesian(clause(k, 1..100), clause(limit, 1..100)), "{k} * {limit} <= 1000"), Extrema, Some(1))`

- Meaning (§5 V5, the Form B of §11.6): Extrema ranks only the
  tuples that pass, by their positions in the 99 × 99 lattice, and
  `/1` keeps the most extreme stratum any of them is in. Three of
  the four corners pass (`(99, 99)` has product 9,801), so the
  order yields `(1, 1)`, `(1, 99)`, `(99, 1)`. Had no corner passed,
  it would yield the passing tuples of the edge stratum instead;
  it yields nothing only when nothing passes.
- Cardinality: `BoundedAtMost(9801)`: the filter's bound, since
  Extrema keeps whole strata and how many tuples a stratum keeps
  depends on the predicate.
- Validity: V4 passes — Extrema requires a non-`None` Lattice
  with ≥2 axes; V5's look-through rule lets the filter sit
  between Extrema and its cartesian input without breaking the
  check.
- Footprint: a barrier sized by the survivors (§6.3). The order
  tests the predicate on each of the 9,801 tuples, ranks the
  survivors' positions by stratum, and then holds the cartesian's
  two axes and the three positions it keeps. R4 and R5 leave the
  filter as written, since the order ranks positions in its input
  (§10.2).
- IR: `ORDER_MATERIALIZE(Extrema, 1, input)` + `DISPENSE`, where
  `input` is the filtered cartesian the operator evaluates on its
  first pull (§9.1).

### 11.3 Union of differently-modified sub-spaces

```text
for [
    for k in 10, limit in 1..=50 where {limit} > 10,
    for k in 100, limit in 1..=500 order halton/20,
]
```

```polydat compile
input cycle: u64
for [
    for k in 10, limit in 1..=50 where {limit} > 10,
    for k in 100, limit in 1..=500 order halton/20,
] {
    x := u64_add(k, limit)
}
```

AST: `union(filter(cartesian(clause(k, 10), clause(limit, 1..=50)), "{limit} > 10"), order(cartesian(clause(k, 100), clause(limit, 1..=500)), Halton, Some(20)))`

- Cardinality: `BoundedAtMost(50 + 20)`: a filter's bound is its
  input's count, so up to 70 tuples, of which 40 + 20 are dispensed.
- Validity: per-sub-space `where` and `order` are independent
  operators inside the union's children. V4 passes for the
  inner Halton — Halton accepts any non-`None` `IndexFn` and
  the wrapped cartesian publishes `Lattice`. V5 not invoked
  (no filter between the inner halton and its cartesian).
- Footprint: sources stream, O(1) per cursor. In the first
  sub-space R5 moves the filter onto `limit` (§10.2): it tests the 50
  values of `limit` once each, and the cartesian, which now has a
  filter among its operands, caches the 40 that pass, a working set
  its op declares with the bound 50. The filter as written held
  nothing; this is the trade R5 declares (§10.10.2). In the second
  sub-space R2 applies at compilation, to the optimized tree and to
  the tree as written alike: `ORDER_MATERIALIZE(Halton, 20)` draws 20
  positions in the `1 × 500` index space (`k in 100` is one value)
  and computes each tuple from its position, so it holds the 20
  positions and never enumerates the 500 tuples. The union keeps a
  finished sub-space's state, since a rewind starts again from its
  first child (§6.2), so the program declares 50 + 20.
- IR (optimized): `PUSH_CLAUSE k` (=10) + `PUSH_CLAUSE limit`
  (1..=50) + `FILTER("{limit} > 10")` + `CARTESIAN(2, cached)` +
  `ORDER_MATERIALIZE(Halton, 20)` + `UNION(2)` + `DISPENSE`. The
  order op holds the comprehension it orders (§9.1), so no IR is
  emitted for its cartesian.

### 11.4 Union with outer reordering

```text
for [
    for k in 10, limit in 1..=50,
    for k in 100, limit in 1..=50,
] order lex/30
```

```polydat compile
input cycle: u64
for [
    for k in 10, limit in 1..=50,
    for k in 100, limit in 1..=50,
] order lex/30 {
    x := u64_add(k, limit)
}
```

AST: `order(union(cartesian(clause(k, 10), clause(limit, 1..=50)), cartesian(clause(k, 100), clause(limit, 1..=50))), Lex, Some(30))`

- Cardinality: `Bounded(min(100, 30))` = 30.
- Validity: `Lex` accepts any input including unions per §3.6;
  this form is the union-and-truncate idiom.
- Footprint: O(1) per cursor (sources stream); the union holds
  one active sub-space at a time; Lex with truncation compiles
  to `ORDER_STREAMING` (a counter wrapper, R1) — no barrier.
  Total per-pull steady state: O(1) plus the operator stack.
- IR (after R1): two cartesian sub-trees + `UNION(2)` +
  `ORDER_STREAMING(Lex, 30)` + `DISPENSE`.

### 11.5 Halton over a union (combined index space)

```text
for [
    for k in 10, limit in 1..=50,
    for k in 100, limit in 1..=50,
] order halton/30
```

AST: `order(union(cartesian(clause(k, 10), clause(limit, 1..=50)), cartesian(clause(k, 100), clause(limit, 1..=50))), Halton, Some(30))`

- Validity: V4 passes. Halton accepts any non-`None` `IndexFn`
  per §3.6; the union's metadata publishes `IndexFn::Concatenation
  { segment_sizes: [50, 50] }` (each sub-space contributes 50
  tuples). The strategy reasons over the combined 100-element
  index space.
- Cardinality: `Bounded(30)` (truncation).
- Footprint: O(1) per cursor (sources stream); O(30) for the
  Halton draws after R2 push-down. Total per-pull steady state
  ~O(1).
- Per-pull behavior: each Halton draw produces an index in
  `[0, 100)`; the Concatenation index function maps it to either
  `cartesian_0[i]` (when i < 50) or `cartesian_1[i - 50]`
  (when i ≥ 50), and the lookup descends into the chosen
  cartesian's lattice.
- Note: this samples the *concatenated* index space, not each
  sub-space independently. The geometry is heterogeneous —
  Halton spreads 30 points smoothly across `0..100`, which lands
  ≈15 points in each cartesian on average. If per-sub-space
  Halton is the intent (15 Halton-spread points within each
  sub-space's own lattice), author it explicitly per N1's "the
  author's form is the intended semantic":

```text
for [
    for k in 10, limit in 1..=50 order halton/15,
    for k in 100, limit in 1..=50 order halton/15,
]
```

Both forms as traversals:

```polydat compile
input cycle: u64
for [
    for k in 10, limit in 1..=50,
    for k in 100, limit in 1..=50,
] order halton/30 {
    x := u64_add(k, limit)
}
for [
    for k in 10, limit in 1..=50 order halton/15,
    for k in 100, limit in 1..=50 order halton/15,
] {
    y := u64_add(k, limit)
}
```

### 11.6 Filter then order vs order then filter

```text
// Form A — order, then filter
fast_corner := for k in 1..10, limit in 1..10 order extrema/1
filtered    := for fast_corner where {k} * {limit} > 50 && {k} * {limit} < 80

// Form B — filter, then order
mid_product   := for k in 1..10, limit in 1..10 where {k} * {limit} > 50 && {k} * {limit} < 80
corner_of_mid := for mid_product order extrema/1
```

```polydat compile
input cycle: u64
fast_corner := for k in 1..10, limit in 1..10 order extrema/1
filtered := for fast_corner where {k} * {limit} > 50 && {k} * {limit} < 80
mid_product := for k in 1..10, limit in 1..10 where {k} * {limit} > 50 && {k} * {limit} < 80
corner_of_mid := for mid_product order extrema/1
for filtered {
    a := u64_add(k, limit)
}
for corner_of_mid {
    b := u64_add(k, limit)
}
```

AST A: `filter(order(cartesian(...), Extrema, Some(1)), "{k} * {limit} > 50 && {k} * {limit} < 80")`
AST B: `order(filter(cartesian(...), "{k} * {limit} > 50 && {k} * {limit} < 80"), Extrema, Some(1))`

- Form A: pick the corner stratum of the 9 × 9 lattice, its 4
  corners with products 1, 9, 9, and 81, then drop those outside
  the band. None passes, so Form A emits nothing.
- Form B: filter to the band first, then pick the most extreme
  stratum any passing tuple is in, by the passing tuples' original
  lattice positions (§5 V5). No corner passes, and six edge tuples
  do, so Form B emits `(6, 9)`, `(7, 9)`, `(8, 9)`, `(9, 6)`,
  `(9, 7)`, `(9, 8)`. It emits nothing only when nothing passes.
- Both are valid. They emit different tuples. The user's
  authored form is the intended semantic; N1 says the optimizer
  does NOT rewrite.

### 11.7 Bounded zip

```text
for (x, y) in (1..=10, 100..200..10)
```

```polydat compile
input cycle: u64
for (x, y) in (1..=10, 100..200..10) {
    a := u64_add(x, y)
}
```

AST: `zip([clause(x, 1..=10), clause(y, 100..200..10)], Strict)`

- Cardinality: `Bounded(10)` (both children cardinality 10, V7
  passes).
- Footprint: O(1) per cursor (sources stream); the zip holds
  one cursor per child and one in-flight output tuple. Total
  per-pull steady state: O(N-arity) = O(2). No barriers.
- Metadata: `index_addressable = Some(Lockstep { length: 10 })`;
  `natural_order = Lockstep`; `materialization = Streaming`.

### 11.8 Cycle zip with one unbounded child

```text
for (tick, color) in zip_cycle({tick_stream}, ["red", "green", "blue"])
```

```polydat compile
input cycle: u64
extern tick_stream: vec_u64 = "[1, 2, 3, 4, 5]"
for (tick, color) in zip_cycle({tick_stream}, ["red", "green", "blue"]) {
    a := hash(tick)
}
```

AST: `zip([clause(tick, {tick_stream}), clause(color, ["red", "green", "blue"])], Cycle)`

- Cardinality: `Unbounded` (tick_stream is unbounded;
  color repeats indefinitely).
- Footprint: O(1). The colours list is indexed under the operand
  plan (§3.3) and read at `i mod 3`, and the `tick` stream, whose
  count is unknown, is the streamed child. Nothing is buffered,
  so the zip is not a barrier.
- Validity: V6 satisfied — no materializing order applied to
  this; zip Cycle accepts a child of unknown count.

### 11.9 Derived streamers from one base

```text
base       := for k in 1..100, limit in 1..100
sampled    := for base order halton/50
boundary   := for base where {k} == 1 || {k} == 100 || {limit} == 1 || {limit} == 100
hot_corner := for boundary order extrema/1
```

```polydat compile
input cycle: u64
base := for k in 1..100, limit in 1..100
sampled := for base order halton/50
boundary := for base where {k} == 1 || {k} == 100 || {limit} == 1 || {limit} == 100
hot_corner := for boundary order extrema/1
for sampled {
    a := u64_add(k, limit)
}
for hot_corner {
    b := u64_add(k, limit)
}
```

ASTs:
- `base`: `cartesian(clause(k, 1..100), clause(limit, 1..100))`
- `sampled`: `order(<base>, Halton, Some(50))`
- `boundary`: `filter(<base>, "{k} == 1 || {k} == 100 || {limit} == 1 || {limit} == 100")`
- `hot_corner`: `order(<boundary>, Extrema, Some(1))`

Each becomes a distinct streamer with independent dispense
state. The compiler does not share mutable evaluation of
`<base>` across derivatives. Sharing the immutable AST or IR is
permitted; each consumer has its own cursors, barrier buffers, and
strategy state.

### 11.10 Continuous parameter sweep

```text
for alpha in 0.0..1.0, beta in 0.0..1.0 order halton/100
```

AST: `order(cartesian(clause(alpha, 0.0..1.0), clause(beta, 0.0..1.0)), Halton, Some(100))`

The two continuous coordinates form a 2-D `cartesian`, not a
`zip` — V7 rejects continuous zip per §5, and "Halton over a
2-D box" is the cartesian semantic. The outer `order(_, Halton,
Some(100))` discharges V8 by sampling 100 quasi-random points
from the box.

Hybrid discrete-and-continuous variant — vary `k` over a small
integer set and `theta` over a continuous angle:

```text
for k in [1, 2, 4, 8], theta in 0.0..6.283 order lhs/50
```

Both forms as traversals:

```polydat compile
input cycle: u64
for alpha in 0.0..1.0, beta in 0.0..1.0 order halton/100 {
    a := f64_add(alpha, beta)
}
for k in [1, 2, 4, 8], theta in 0.0..6.283 order lhs/50 {
    b := f64_add(to_f64(k), theta)
}
```

AST: `order(cartesian(clause(k, [1, 2, 4, 8]), clause(theta, 0.0..6.283)), Lhs, Some(50))`

- Cardinality (first form): `Bounded(100)` — V8 discharged by
  the outer `order(_, Halton, Some(100))`; Halton over a
  Continuous 2-D box samples 100 quasi-random points.
- Cardinality (hybrid form): `Bounded(50)` — V8 discharged by
  the outer `order(_, Lhs, Some(50))`; Lhs over a Hybrid
  4-element × continuous-interval space stratifies both axes
  and emits 50 paired samples.
- Validity: V4 passes (Halton/Lhs both accept Continuous and
  Hybrid `IndexFn` per §3.6); V7 not invoked (no zip in either
  AST); V8 passes (both wrap their continuous coordinates in
  an `order(_, _, Some(n))`).
- Footprint: O(1) per cursor (clause sources stream — for
  continuous, the "cursor" is the sampling-strategy's draw
  state, not a buffer of the interval); `ORDER_MATERIALIZE`
  barrier of size O(100) (or O(50)) for the drawn samples
  after R2 push-down. The 2-D continuous interval itself is
  never materialized.
- IR (first form, after R2): `PUSH_CLAUSE alpha (0.0..1.0)` +
  `PUSH_CLAUSE beta (0.0..1.0)` + `CARTESIAN(2)` +
  `ORDER_MATERIALIZE(Halton, 100)` + `DISPENSE`. The
  order draws 100 K-D Halton points in
  `[0,1)^2` and emits each as a `(alpha, beta)` tuple by
  affine mapping the unit square onto the input intervals
  (which are also `[0,1)`, so the mapping is identity).
- Metadata (first form): `cardinality = Continuous {
  intervals: [(0,1), (0,1)], measure: Uniform }` *before*
  the outer order, `Bounded(100)` after; `index_addressable =
  Some(Continuous { ... })` before, `Some(Lattice { axis_sizes:
  [100] })` at the order's output (per §10.7: an order's output is
  one axis of its selection); `natural_order = PendingSampling` before
  (a continuous cartesian has no order until it is sampled),
  `Strategy(Halton)` after.

This is the canonical continuous-parameter-sweep idiom. Most
real workloads with continuous coordinates take this shape:
declare the parameter ranges as continuous, wrap in a sampling
order with a finite truncation, dispense `Bounded(n)` tuples.
If two continuous coordinates need to be paired in lockstep
rather than swept jointly, see §11.11.

### 11.11 Sample-then-zip (lockstep continuous pairing)

Two continuous coordinates that should advance **in lockstep**
(coordinate-i of A paired with coordinate-i of B for some
externally-determined ordering of i) cannot use direct
`zip(continuous_a, continuous_b)` — V7 (§5) rejects continuous
zip because lockstep needs an integer "i-th element" and
continuous sources have none. The valid form is
sample-each-first then zip the discrete outputs. The text grammar's
tuple form zips clause sources, not comprehensions, so this tree is
built through the programmatic algebra:

```rust
let samples = |name: &str| {
    Comprehension::order(clause(name, 0.0..1.0), StrategyName::Halton, Some(100))
};
let paired = Comprehension::zip(vec![samples("alpha"), samples("beta")], ZipMode::Strict);
```

In text, two sampled spaces combine as a union
(`for [ for a in 0.0..1.0 order halton/100, for a in 2.0..3.0 order
halton/100 ]`), and two continuous axes are sampled jointly as §11.10
does:

```polydat compile
input cycle: u64
for [
    for a in 0.0..1.0 order halton/100,
    for a in 2.0..3.0 order halton/100,
] {
    b := f64_add(a, 1.0)
}
```

ASTs:
- `samples_alpha`: `order(clause(alpha, 0.0..1.0), Halton, Some(100))` → cardinality `Bounded(100)`
- `samples_beta`: same shape, different binding name
- `paired`: `zip([samples_alpha, samples_beta], Strict)`

- Cardinality (paired): `Bounded(100)` (zip-Strict requires equal cardinalities; both children are Bounded(100) so V7 passes).
- Validity: V8 discharged at each sub-comprehension by the inner Halton sampling; V7 accepts because both zip children are now discrete (Bounded). The lockstep pairing is well-defined: the i-th alpha-sample paired with the i-th beta-sample.
- Footprint: each inner `order(_, Halton, 100)` is a O(100) barrier producing 100 discrete tuples; the outer `zip(Strict)` is streaming O(N-arity). Total: two O(100) barriers + streaming zip = O(200) working set.
- Semantic contrast: `paired` produces 100 specific `(alpha_i, beta_i)` tuples where alpha_i is the i-th Halton draw on [0,1) and beta_i is the *independent* i-th Halton draw on [0,1). This is **not** the same as `order(cartesian(...), Halton, Some(100))` from §11.10, which produces 100 specific (alpha, beta) pairs drawn jointly from the 2-D Halton sequence over `[0,1)²`. The joint form has 2-D low-discrepancy properties (no clustering in the box); the paired form has 1-D low-discrepancy on each axis but the *joint* distribution is two independent 1-D Halton draws, which is **not** 2-D low-discrepancy.
- When to use which: joint form when you want uniform coverage of a 2-D space; paired form when alpha and beta represent two parameters that are externally constrained to vary together (e.g. "the i-th iteration's alpha and beta come from independent draws"). The user's authored form is the intended semantic; N1 says the optimizer does NOT rewrite between them.

### 11.12 Dependent-source cartesian

§3.2 allows clause N's source to reference clause M's variable
for M < N. The cartesian is still well-formed and dispenses
correctly, but the metadata algebra (§10.7) cannot publish a
closed-form `IndexFn`:

```text
for k in 1..10, replicas in 1..(2 * {k})
```

The dependent form, and the wider independent form with a filter that
the Optimizer bullet below suggests for Halton sampling:

```polydat compile
input cycle: u64
for k in 1..10, replicas in 1..(2 * {k}) {
    a := u64_add(k, replicas)
}
for k in 1..10, rep in 1..18 where {rep} <= 2 * {k} order halton/20 {
    b := u64_add(k, rep)
}
```

AST: `cartesian(clause(k, 1..10), clause(replicas, 1..(2 * {k})))`

- Cardinality: depends on `k`. For each `k` value the second axis has `2*k - 1` elements (range 1 to 2*k exclusive). Total: Σ(i=1..9) (2i-1) = 81 tuples. The metadata does not evaluate the dependent expression and never reports a dependent count as exact (§6.1): it reports `Unbounded` for this text, whose second source declares no count, and `BoundedAtMost(product)` for a tree whose dependent source declares one. The traversal counts the 81 when it opens.
- Validity: V1 (disjoint names) passes; the dependent source is permitted by §3.2.
- Metadata: `index_addressable = None` because the axis sizes are runtime-dependent on prior axes' values (per the dependent-source rule in §10.7.2). No closed-form bijection from `0..81` to the dispensed tuples exists — computing the i-th tuple requires walking the dependent enumeration.
- Footprint: O(1) per cursor (each clause streams); the cartesian holds two cursors and one in-flight tuple. Same shape as a non-dependent cartesian.
- Optimizer: R2 push-down does NOT fire over a dependent cartesian. `order(this, Halton, Some(20))` would materialize all 81 tuples and then apply Halton selection — no closed-form index lookup possible. If the workload needs Halton-spread sampling over this space, the user should either restate as a non-dependent shape (e.g. `cartesian(clause(k, 1..10), clause(rep, 1..18)) where {rep} <= 2 * {k}` — which is a wider cartesian + filter, and IS index-addressable) or accept the materialization cost.
- IR: `PUSH_CLAUSE k (1..10)` + `PUSH_CLAUSE replicas (1..(2*{k}))` (with `{k}` resolved per-pull from the cursor) + `CARTESIAN(2)` + `DISPENSE`. The cartesian opcode handles the dependent enumeration by resolving the second clause's source against the current k-cursor's value each time the k-cursor advances.

### 11.13 Two consumption surfaces from one comprehension

A single comprehension can be consumed at either order (§9.5):
as a stream of coordinate tuples (first-order) or as a stream
of scoped kernel instances (second-order). Each surface
maintains its own dispense cursor; pulling from one does not
advance the other.

```text
sweep := for k in 1..10, profile in ["small", "large"]
```

```polydat compile
input cycle: u64
sweep := for k in 1..10, profile in ["small", "large"]
for sweep {
    a := hash(k)
}
```

AST: `cartesian(clause(k, 1..10), clause(profile, ["small", "large"]))`.
The sources read no name of the enclosing scope, which is what lets a
stream dispense them: a comprehension that reads one, such as §11.1's
`profile in {profiles}`, is refused on these surfaces with
`ContextRequired` and is traversed with `for` (§9.5.2).

Three consumption patterns from the same `sweep`:

```rust
// `sweep` is the StreamerValue the wire carries; `compiled()` is
// its CompiledComprehension. `parent` is a PolydatKernelScope over
// the canonical kernel (an Arc<PolydatKernel>) and the enclosing
// parent kernel (an Arc<dyn Kernel>, on any engine).
let compiled: CompiledComprehension = sweep.compiled()?;
let parent = PolydatKernelScope::new(canonical, parent_kernel);

// First-order: a stream of coordinate tuples.
let mut coords: CoordinateStream = sweep.coordinate_stream()?;
while let Some(tuple) = coords.advance()? {
    log::info!("coords: {tuple:?}");
}

// Second-order: a stream of scoped kernel instances. A tuple the
// parent refuses to bind is a ScopeBind error, after which the
// stream goes on to the next tuple; any other error ends it.
let mut kernels: ScopedKernelStream<PolydatKernelScope> =
    compiled.scoped_kernel_stream(parent.clone());
loop {
    match kernels.advance() {
        Ok(Some(scoped)) => record(run(&scoped.scoped)),
        Ok(None) => break,
        Err(RuntimeError::ScopeBind { coords, error }) => {
            log::warn!("not bound: {coords:?}: {error}");
        }
        Err(other) => return Err(other.into()),
    }
}

// One-shot: scope a specific coordinate tuple into a kernel instance,
// or ScopeBind when the parent refuses it.
let replay_coords = load_from_log("entry-42");
let scoped = compiled.scope_once(&parent, &replay_coords)?;
let result = run(&scoped.scoped);
```

Properties illustrated:

- The three surfaces are constructed by three independent
  factory calls on `sweep`. Each returns a fresh handle with
  its own dispense state.
- `coords` and `kernels` produced from the same `sweep`
  advance independently. Pulling 5 tuples from `coords` does
  not move `kernels`'s cursor; `kernels` still emits its full
  sequence starting from the beginning.
- Two `CoordinateStream` instances would also advance
  independently — there is no "the cursor" for a comprehension,
  only "this streamer's cursor."
- `scope_once` does not consult or advance any cursor. It's
  the pure-function form of "coordinate tuple → scoped kernel
  instance," useful for replay, debugging, point queries, and
  anywhere a stream isn't the right abstraction.
- The compiled IR is shared across all three surfaces (immutable
  per §9.1) — instantiating multiple streamers does not
  re-compile the comprehension, it only allocates per-streamer
  state (cursors, barrier working sets, PRNG draws if any).

---

## 12. Guaranteed properties

This specification guarantees the following properties:

1. **Composition is the only special case.** There are six
   constructors. Anything else is composition. No "this form
   is a parsing exception" carve-outs.
2. **Validity is decided before execution, mostly by local rules.**
   Axioms C1-C2 and V1, V2 and V4-V9 are local rules at one AST
   node given its children's properties, judged in one bottom-up
   pass (`validate`). Three judgements are made elsewhere. V3 is a
   separate top-down walk that threads the names enclosing
   cartesians bind and is judged against what the surface
   supplies (`check_names`, §5 V3). V8 at the point of dispense is
   a check of the root's cardinality, made by the surfaces that
   dispense (`check_dispensable`, §9.6). V4 over a context-required
   source is judged from what its text declares, and decided at
   the strategy once the source is evaluated, at run time
   (§10.7.8).
3. **Memory and dispense bounds are derived at compile time.**
   §6.1 propagates cardinality; §6.2 propagates footprint. Every
   working set a program holds is declared by its op and bounded
   without execution where the counts it depends on are known then;
   where a count is known only when the program runs, as for a
   cycle zip without an operand plan or with a buffered operand of
   unknown count, or a cartesian that caches a child of unknown
   count, the working set is declared without a bound (§6.3, §9.3).
4. **The runtime is a small operator language.** §9.1's eight
   opcodes are enough to execute every well-formed AST. New
   user-visible features (new clause sources, new ordering
   strategies) don't add opcodes — they parameterize existing
   ones.
5. **Algebraic equivalences are documented and direction-
   tagged.** §7's rewrite rules tell the optimizer (§10) which
   transformations preserve semantics. §7's equivalences define
   *correctness*; §10's rules reduce cost. R1 and R2 are
   compilation eligibilities, applied to whatever tree is compiled:
   an `ORDER_MATERIALIZE` evaluates its input by position (§9.1),
   so an order's working set is its selection whether or not the
   tree was optimized. The AST rewrites (R0a, R0b, R4-R6) reduce
   the work an evaluation does; R5, for one, tests a per-axis
   predicate once per value of its axis instead of once per tuple
   (§10.5). A bare interpreter on the un-optimized AST is correct.
6. **Streaming is the default, materialization is explicit.**
   §6.2's footprint table and §9.3's resource bound together
   guarantee that the only memory above per-operator constants
   is in working sets an op declares: the named barriers (non-Lex
   `order`, `zip(Cycle)`'s buffered children) and the cache of a
   cartesian with a child that is not position-addressable
   (`CartesianHold::Cached`), each bounded as §9.3 states. R5 can
   add a cache: the per-axis filter it pushes under a
   cartesian is such a child, so the cartesian caches every child
   after its first, a working set bounded by the sum of their counts, which
   the filter as written, over the whole product, did not hold. R0b
   can add to one, when it flattens a cartesian read by position into
   one that caches. Each declares that trade with the cache's bound
   and is made only when the bound is known at compile time
   (§10.10.2); R5 fires only under the guard of §10.9.6.

---

## 13. Implementation correspondence

- `polydat_grammar::comprehension::ast::Comprehension` is the
  canonical six-variant operator tree. The grammar crate's
  comprehension modules (`ast`, `spec`, `metadata`,
  `cardinality`, `strategy`, `source`) are re-exported under
  `polydat_core::iteration::comprehension` at the same names.
- The text front end (the grammar crate's internal `parse` module,
  reached from the `for` token, and for a host
  `spec::parse_comprehension_algebra`) produces a flat
  clause/predicate/order form that `spec::clauses_to_algebra`
  converts into that tree before validation or retention; the flat
  form is the parser's intermediate, never a retained
  representation. `spec::parse_text` and `spec::ComprehensionSpec`
  (both `polydat_grammar::comprehension::spec`) are the same
  normalization for text and serde input handed in directly.
- `polydat_core::iteration::comprehension::validate` enforces
  V1–V9; `polydat_grammar::comprehension::metadata` performs
  bottom-up propagation; `polydat_core::iteration::comprehension::optimize`
  applies §10; `polydat_core::iteration::comprehension::ir` defines
  the immutable stack program.
- `polydat_core::iteration::comprehension::surfaces` implements the
  static algebra consumers (§9.5), while
  `polydat_core::iteration::comprehension::runtime::evaluate_indexed`
  performs scope-dependent tuple evaluation against a `Lookup` view
  of the scope, holding the tuples by position;
  `evaluate_for_iteration` is the same evaluation with every tuple
  computed. `strategies`, `predicate`, `eval`, `eval_source`,
  `source_values`, and `streamer_value` are likewise
  `polydat_core::iteration::comprehension` modules.
- Strategy selection uses the closed `StrategyName` enum. There
  is no user-callback ordering escape hatch. The text front end
  rejects a strategy name outside the set, `custom(fn)` included,
  with a parse error that lists the set.

---

## 14. Explicit boundaries

The following behaviors are outside the comprehension contract.
Their absence is defined behavior and reserves no semantics.

### 14.1 Optimizer catalog ends at R6

R3 and R7 are retired (§10.2), and R8, R9, and R10 are reserved
identifiers; none has rewrite semantics. The optimizer does not narrow a source range from a
predicate, replace a range with a discrete literal set, or
short-circuit an axis from monotonicity. Authors express those
source restrictions directly. The unrewritten filter remains
semantically correct.

### 14.2 Continuous-coordinate predicates are opaque

Any predicate that references a continuous-cardinality
coordinate receives `OpaqueReason::Continuous`. R5 does not
push it down; the predicate executes per sampled tuple. Authors
who intend a smaller continuous domain declare the narrower
interval in the source.

### 14.3 Consumers do not share evaluation state

Related or identical comprehensions may share immutable AST
and IR values only. They do not share source cursors, emitted
tuple caches, barriers, or strategy state. Derived consumers
evaluate their base independently.

### 14.4 Strategy set is closed

Strategies are the variants of `StrategyName`; there is no
out-of-tree callback or registration hook. Adding a strategy is
a coordinated source change across parsing, metadata,
validation, execution, optimization eligibility, serde, and
tests.

### 14.5 Predicate recognition is conservative

R5 recognizes exactly the catalog in §10.9.5. Polynomial
factorization, conditional-expression reasoning, and semantic
analysis of arbitrary Polydat calls are opaque. R5 leaves an
opaque predicate where it was written, and it executes per tuple.
The rules that do not consult the analyzer still move its filter
like any other: R0a drops an untruncated `Lex` order over it, R4 distributes
it over a union, and R6 folds it with a chained filter.

### 14.6 No parallel owner

There is no separate comprehension `iteration` module or `order`
module: iteration is implemented in `runtime` and `surfaces`, and
ordering in `strategies`. There is no comprehension-specific
source-synthesis module: a child scope over a tuple is built by the
general nested-kernel protocol the `for` construct and tile
projections use. These absences are architectural constraints: a
second module implementing the same behavior would create competing
semantics.

### 14.7 Cursor partitions are a source, not an extension

The iteration pattern `p in rows.partitions`, over a cursor `rows`, or
`p in partitions("*/4", n)` is ordinary clause-over-list semantics
per §3.1 and §8.1. `rows.partitions` is a projection that is the whole
source: it reads the wire `rows__partitions` of the scope the
comprehension is evaluated in, as a bare name reads its wire, and
yields the iteration interior of the `PartitionList` it carries, one
`Partition` per value (§3.1.2). The read is by the wire, so the name
the source reads (§5 V3, §10.9.1) is `rows__partitions` and not `rows`,
as `all(<cursor>)` reads the cursor's extent outputs. The
partition-spec language, the `partitions` projection wire, and the
cursor-declaration `over <element>` syntax are
[Cursor Partitions](cursor_partitions.md) §7.2 and
[The for Construct](for_traversal.md#sec-projection-sources); the
algebra sees a plain list-source comprehension, and cursor narrowing
happens at activation, resolved against the element.

A record's member is read the same way: `k in p.xs` reads the wire
`p__xs`, and so does `p.xs` inside a source expression (`k in
p.xs[1..]`), which a cursor's projection may not be
([The for Construct](for_traversal.md#sec-member-sources)); in a body,
a member of a record of the scope around it is the body's input of the
dotted name, `p.xs`, and the source reads that.

A `for` statement's compile refuses a projection its scope has no wire
for, a name that is neither a record nor a cursor, a member the record
lacks or a cursor with no such projection, and does not leave it to
V3. A stream has no scope, so it refuses a
comprehension that reads a projection as it refuses any name of a
scope, naming the wire the projection reads.

### 14.8 The flat parse form is internal

The text parser produces a flat form on its way to the canonical tree,
and that form and the parser are internal to `polydat_grammar`: no
public signature names them. Text is converted to the tree through
`spec::parse_comprehension_algebra`, a specification document through
`ComprehensionSpec::into_algebra` or `spec::parse_text`, and a source
expression through `spec::parse_source`. A producer, a traversal, a
streamer, and a compiled program hold the canonical tree, no stage
downstream of the lowering branches on the form a comprehension was
written in, and the lowering never bypasses the canonical validation
(§5).

### 14.8.1 Authoring source text from host values is the host's

A host that renders its own values into comprehension text is
responsible for that rendering: it emits syntactically valid typed
literals, the same ones §8 accepts. Polydat formats a value that is
already inside a kernel, through the ordinary value, interpolation,
and adapter contracts. The canonical tree never takes a parser-compatibility type
from either direction (§14.8).

### 14.9 Traversal activation is not module construction

A child scope over a tuple is a fresh kernel over the body's program
with the tuple and the captured scope bound ([The `for`
Construct](for_traversal.md) §3.2). It is not built through the scope
module protocol ([Subcontext Construction](subcontext_construction.md)),
which serves modules and is separate from traversal activation; a
traversal activation does not use it. The runtime evaluator
(`runtime::evaluate_for_iteration`) defines the only tuple order for
a canonical tree: a host that evaluates the same tree gets the same
order, and no static-interpreter shortcut replaces the evaluator. A
comprehension the scope-less surfaces cannot evaluate, a
context-required source or a predicate that reads a name of the scope
it is compiled in, is refused with an error naming it (§9.5.2), never
dispensed empty. A source that reads a name resolved nowhere, bound
neither by an earlier axis nor in that scope, is not one of these
(§5 V3): the compile refuses it in either mode with
`ValidationError::V3UnresolvedNames`.

## 15. Open design questions

### 15.1 Stream-first evaluation on the traversal path

**Resolved.** The traversal path addresses tuples by position, and
this section records the rule that holds there.

The traversal surface is random access by contract
(for_traversal.md §3.6 and §5.4: `len`, `seek`, `activation(index)`, fibers
partitioned by index), so a traversal cannot consume its tuples as a
one-pass stream. Instead, opening a traversal evaluates every source,
so every source error surfaces at open, and holds the comprehension's
tuples by position (`runtime::evaluate_indexed`). Each activation
computes its own tuple from its position, so `order halton/n` over a
large product holds the product's axes and n positions rather than
the product. The per-shape costs are for_traversal.md §5.2's growth
table.

Stream-first execution in the one-pass sense holds on the streaming
surfaces (§9.5), where the IR interpreter pulls each operand and
materializes only at a declared barrier (§9.6). A cycle zip on either
path holds its children by the operand plan (§3.3), and an order on
either path executes R2 by selecting positions (§10.2). No source the
algebra can express is infinite, so "unbounded" means a count unknown
at compile time, and such a child is evaluated at open when it is the
source of a traversal.

The reference evaluator, `runtime::evaluate_for_iteration_materialized`,
materializes every node. The equivalence harness
(`polydat/tests/indexed_equivalence.rs`) is the oracle for the
position-addressed evaluator: over every comprehension shape the two
yield the same tuples in the same order, fail with the same error,
and report the same clause yields. It holds the stream to the same
evaluation: on every shape the validator accepts, the optimizer's
rewrite is accepted too and ends as the tree as written does, and
the stream yields the traversal's tuples. No rewrite is excused.

---
type: guide
title: Porting to 0.19.0
timestamp: 2026-12-16
description: "The 0.19.0 release notes as a host reads them, covering every change since 0.18.0: a list literal of values computed per cycle, the postfix index and slice of a list, a list's tail and last element, the any_of and all_of reducers, a zip over list wires and record members, stream inputs the host appends to with folds carried across appends, segments, sliding windows and the end of a stream, shared and distributed streams that every fork and every kernel built under a scope reads and writes, and a fold's function written as an expression; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.19.0

This guide covers porting a host from polydat 0.18.0 to 0.19.0. The
changes in 0.18.0 are in [Porting to 0.18.0](porting_to_0_18_0.md).

Issue #3 asked for a windowed stability rule written as a natural
expression over a window the host cuts, with general facilities and no
node of the rule's own. Its two forms now compile, close to the issue's
text:

```text
settled(rates: vec_f64, step_s: f64, round: f64, margin: f64) -> (ok: bool) := {
    n  := min(max(ceil_u64(round / (step_s * vec_last(rates))), 6), vec_len(rates))
    p  := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin: margin)
    ok := has_value(p.settled_scale)
}

qualifies(s: bool, c: f64, k: u64, step_s: f64, round: f64) -> (ok: bool) := {
    ok := s && c * step_s * k >= round
}
p  := stability_profile(w, [6, 12, 24, 48, 120], buckets: 6, margin: 0.05)
ok := any_of(for (s, c, k) in (p.stable, p.center, [6, 12, 24, 48, 120]),
             map: qualifies(_, _, _, step_s: step_s, round: round))
```

`tests/windowed_rule.rs` runs both on every engine against the rule
computed in Rust. Part 3 lists what each piece is, and Part 4 what of
the issue's spelling stays apart.

## Part 1: what stops compiling

### In programs

| Change | Who notices | What to do |
|---|---|---|
| A list written with commas takes no empty element and no trailing comma ([polydat_grammar.md](../design/polydat_grammar.md) §1.4): a comprehension's list source with a comma first, doubled or last (`k in [, 5, 6]`, `k in [1,, 2]`, `k in 1, 2,`), which dropped the empty element and read the list as the elements left, and a zip group with a trailing comma (`(a, b) in (xs, ys,)`), are refused with ``the list `[, 5, 6]` has an empty element; a list holds a value between each two commas, and no comma before its first element or after its last (polydat_grammar.md §1.4)``; a trailing comma in a module's parameters or outputs and in a function type's parameters (`m(a: u64,)`, `fn(f64,) -> f64`), which were taken, is refused with ``the parameters of module 'm': the comma at line 1, col 9 is followed by `)`, not another element; …``, and two parameters with no comma between them (`m(a: u64 b: u64)`), which were taken, with ``expected `)`, got `b` ``. A list literal and a call's arguments, refused before, are refused with the same rule named | a program with such a comma | delete the comma, or write the element |
| A string literal in a `for` header that does not close on its line is refused, ``unterminated string at line 1, col 17: a string in a `for` header closes on the line it opens on (polydat_grammar.md §16.1)``, where inside an open bracket the header ran on through the lines after it, taking in their comments and statements | a program whose `for` header held an unbalanced quote | close the string |
| A `Strict` zip whose children's lengths are all known when the program is built (literal lists, ranges over constants, sources the build evaluates) and differ is refused then, in a `for` statement, a producer, a `fold` and a tile's `@for` ([comprehension_forms.md](../design/comprehension_forms.md) §3.3, §5 V7): ``` `for (a, b) in ([1, 2, 3], [4, 5])` at line 3, col 1: V7: zip in Strict mode: its children differ in length (`a`: 3, `b`: 2), and a strict zip pairs them by position to the end of each; `zip_truncate` pairs them to the shortest, and `zip_cycle` repeats the shorter ```, where it built and failed when its traversal opened, ``zip strict: child lengths differ ([3, 2])``, and a `fold` of it was refused with ``a value this program computes at build could not be computed: fold at …: the source failed: zip strict: child lengths differ ([3, 4])``. A zip with a child whose length only the run knows (a wire, a placeholder of an extern) builds and fails when it opens, as before, and a `fold` over it fails when it is read, with the same attributed message on every engine | a program with such a zip, which could never run | make the lengths agree, or write `zip_truncate` or `zip_cycle` |

### In Rust

| Change | Who notices | What to do |
|---|---|---|
| `iteration::comprehension::ValidationError` has the variant `PredicateSyntax { predicate, reason }`, a `where` predicate that is no expression (Part 2) | a match that names every variant | handle `PredicateSyntax` |
| `polydat_grammar::comprehension::spec::SourceParseError` has the variant `EmptyElement(String)`, a list source with an empty element (Part 1, "In programs") | a match that names every variant | handle `EmptyElement` |

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A `Strict` or `Truncate` zip takes a child whose count the build does not know ([comprehension_forms.md](../design/comprehension_forms.md) §3.3, §5 V6): a source over a wire, a placeholder, a record's member, or a range or generator reading a name. `for (t, x) in ({ticks}, 1..10) { … }` and `fold(for (s, c) in (p.stable, p.center), …)` were refused with ``V6: `zip` cannot materialize a Unbounded stream``; they build, the zip counts each child when the traversal opens, and a `Strict` mismatch fails there with ``zip strict: child lengths differ ([4, 9])``, on every surface. `validate` no longer returns `ValidationError::V6UnboundedDiscrete` for a zip; a non-`Lex` order over an input of unknown count is refused as before | a program or a tool that relied on the refusal, or matched it | expect the mismatch when the traversal opens; `zip_truncate` pairs to the shortest child |
| A comprehension source that is a call or any other expression yields what a wire of its type yields ([for_traversal.md](../design/for_traversal.md) §3.3): a list's elements in its lane's wide scalar, a scalar itself, a string's tokens. `for x in vec_slice(rates, 1, 3)` typed `x` as the node's return type, `vec_f64`, and every activation failed with ``type mismatch writing to slot 'x': expected VecF64, got F64``; `x` is an `f64` and each activation binds an element. A source that is one name or a projection was typed so already | a program whose element was typed as a list and read as one, which never ran | read the element as the element it is |
| A placeholder of a string literal that holds an index or a slice parses, so it is interpolated ([polydat_grammar.md](../design/polydat_grammar.md) §9, §6.4): `"first {xs[0]}"` was the text `first {xs[0]}` and is the string of `xs`'s first element. A placeholder that does not parse is text, as before | a program whose literal text held `{name[…]}` | escape the braces, `{{xs[0]}}`, for the text |
| A list literal in a place that takes only a constant (an extern's default, a typed `shared` cell's start, a constant list parameter such as `is_one_of`'s `allowed`) is refused with ``a list literal here is a constant, fixed when the program is built, and its element `n` is not a literal; a list of values computed per cycle is a wire, which a binding, an argument of a wire parameter or an operand takes (polydat_grammar.md §2.5)``, where every list literal with a computed element was refused with ``a list literal is a constant, and its element `n` is not a literal; build a list of values computed per cycle with a node that makes one`` | a tool or a test that matched the old text | match the new text |
| A `fold`'s function argument, its `map:` or its `step:`, written as an expression with no hole that reads the comprehension's element names (`map: x * 2.0`, `map: to_f64(i)`), is the function of those names ([carried_folds.md](../design/carried_folds.md) §3.4.1, §3.8), where it was refused with ``its map `…` is a value, not a function``; passed to a module's function parameter (`mean_of(for x in xs, map: x)`) it is passed on as written to the fold that uses it. An element name read so is no name of the scope: `fold(for i in 0..4, f64_add(_, _), 0.0, map: to_f64(i))` made `i` a `u64` coordinate of the program, read nowhere, and makes none | a program that relied on the refusal, or a host that wrote the stray coordinate | nothing |
| A `fold` takes the named arguments `split:`, `keep:`, `last:` and `unstep:` of a fold over a stream (Part 3); on a fold whose source reads no stream each is refused with ``its `split:`, `keep:`, `last:` and `unstep:` are a fold over a stream's, and its source reads no stream``, where a name the fold did not take was refused with ``unknown parameter`` | a tool that matched the old text | match the new text |
| `WriteError` has the variant `Stream { stream, reason: StreamRefusal }`, a refused stream write or a host write to a slot a stream owns; `WriteError` is `#[non_exhaustive]`, so a match with a wildcard arm compiles as before | a host that names every variant | handle `Stream` |
| `ScopeKernel::commit_write_throughs` commits its kernel whether or not the module has write-through bindings, where it returned at once for a module with none: a kernel's commit then publishes its appends to the `shared` streams of the scopes around it (Part 3), and for a kernel with no write-through and no such append it does nothing, as before | a host that relied on the early return | nothing |
| `ScopeKernel::release_child` publishes what the released child appended to the `shared` streams of the scopes around it and did not commit, as the child's drop would (Part 3); it removed the registry entry alone. Its signature is unchanged | a host that releases a child that appended to a `shared` stream | nothing |
| `SharedCellError` has the variant `StreamOwned { name }`: `attach_shared_cell` on a slot a stream owns is refused with it, and `StreamFeed { name, reason }`: a binding of a kernel whose segmented fold is named as a `shared` stream of the scope and does not fit it. `WriteThroughError` has the variant `Stream { stream, error }`, a contribution to a `shared` stream that a commit had refused or that failed when the commit applied it. `StreamRefusal` has `NotOwner`. Each enum is `#[non_exhaustive]` | a host that names every variant | handle the variants |
| `Kernel::streams` lists, after the kernel's own streams, the `shared` input streams of the scopes around it that the kernel may append to, and `StreamInfo` has the fields `shared`, `contributions`, `failed` and `dropped` | a host that builds a `StreamInfo` or expects only the kernel's own streams | add the fields; filter by `shared` |
| The standard library has seven modules more for distributed streams, `welford_of`, `welford_merge`, `kahan_of`, `kahan_merge`, `extremum_of`, `min_merge` and `max_merge` (`reducers.polydat`, Part 3). A program's module of one of these names is the one its calls reach, as before; a directory's file of one is recorded as hiding the standard library's (`ModuleShadow`) | a program or a directory with a module of one of these names | nothing, or rename the module |
| A refusal of a module's inlined body, and a label of a node the body places, name the body's names as the body writes them ([module_system.md](../design/module_system.md) §8): ``f_w(g: fn() -> Welford, …) := { m := g().nomem }`` was refused with ``` `__f_w_0_g().nomem` … `__f_w_0_g()` has members ``` and is refused with ``` `g().nomem` … `g()` has members ```, and a body's binding `t` read as `t.nomem`, as `t + 1.0` or as `hash(t)` was ``` `.f_0_t` ``` or ``` `__f_0_t` ``` and is `` `t` ``. A member read of a call of an unknown function, `nosuc(cycle).mean`, was refused with ``` `nosuc(cycle)` is a u64, not a record, so it has no member `mean` ``` and is refused as the unknown function, ``unknown function: 'nosuc'`` with ``Did you mean 'cos'?`` | a tool or a test that matched the old text | match the new text |
| A type mismatch from a binding's or an extern's value names the binding or the extern alone, `'ls_u'`, where it named the passthrough the compiler reads it through beside it, `'ls_u' (__port_ls_u)`; a run-time failure of such a node, and a refusal of an unlabelled one, name no `__port_` function either | a tool or a test that matched the old text | match the new text |
| Three refusals name what the program wrote: a `shared` record whose starting value reads a coordinate names the member, ``the starting value of shared 'w.level' reads the coordinate …``, where it named the cell `'w__level'`; a refused `fold` body whose function argument was written as an expression (`map: i * 3`) shows the expression where it showed the function made of it, `` `__fold_fn_0(i: i)` ``; and a fold over a stream of records whose element is no name (`for _ as r in samples`) is refused by the clause as written, where the refusal named the member columns `_ as r__a` | a tool or a test that matched the old text | match the new text |
| The standard library has ten modules more, `any_of`, `all_of`, `any_step`, `all_step` and the six segmenting reducers of Part 3, `welford_segments` to `ewma_segments` (`reducers.polydat`), and the library has the nodes of Part 3. A program's module of one of these names is the one its calls reach, as before; a directory's `any_of.polydat` is now recorded as hiding the standard library's (`ModuleShadow`) | a program or a directory with a module of one of these names | nothing, or rename the module |
| A program holding a tile releases its tile program when the last kernel, fork or child that runs it is dropped, on every engine ([polytile.md](../design/polytile.md) §7.1, "Lifetime"): the tile's projection bodies, the body programs built for each engine and their native code went with it, where every compiled render step (the closure tier's, native's, pure native's, and an interpreter cone's) kept one count of the tile program for good, so every tile built on any engine but the interpreter with cones off kept its bodies and their code mapped for the life of the process. The tile superfuzzer's deep tier grew the process's mappings by about 3 a combination until `vm.max_map_count` refused an allocation, about 20,000 combinations in | a long-running host that builds and drops programs with tiles | nothing |

| A projection of a name that is neither a record nor a cursor is refused saying so, ``source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions` ``, where it was ``… `rows` is not a cursor in this scope, so it has no `partitions` projection`` (with ``, and no scope around it declares a cursor `rows` `` in a body, as before); a member the record lacks, `for k in p.ys`, is refused with ``source `p.ys`: `p` has members `xs`, `n`, and no member `ys` ``; and a cursor's projection inside a source expression with ``the projection `rows.cursor` of the cursor `rows` is read inside a source expression; a source reads a cursor's projection only as the whole source (`x in rows.cursor`), so bind it to a name first (`v := rows.cursor`) and read the name``, where it was ``the projection `rows.cursor` is read inside a source expression, where no scope supplies it; a source reads a projection only as the whole source …`` | a tool or a test that matched the old text | match the new text |
| A `for` expression that is a list literal's element is one item of the list, as one that is a call's argument is ([polydat_grammar.md](../design/polydat_grammar.md) §16.1): `[for k in 0..3, 2]` is a list of two, where the capture took `, 2` into the comprehension and refused it; and in both, a comma followed by a zip group, `f(for (a, b) in (xs, ys), (c, d) in (xs, ys), g)`, goes on to the group as a further clause, where it ended the comprehension there | a program that relied on the refusal | nothing |
| An unbracketed list source is a list of words ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.4): an element with a blank or a `#` in it (`k in a, j in`, `k in a, #for k in b`) makes the text no list but an expression, which the build evaluates or refuses, where it was a list of the elements as strings | a program with such a list | quote the strings, `k in ["a", "j in"]` |
| The printer writes a tile so it reads back as the same tile: a directive's header that would hold the tile's open delimiter (a union's `[ for …` under the delimiters `[ ` and `]]`) has the blanks inside its brackets dropped, `[for …]`, and a block's `}` after static text that ends in the sigil and `for` or `if` follows it with no blank, which would make a directive of it | a tool that compared printed tiles | nothing |
| A `where` predicate that is neither a predicate nor, its placeholders bound, an expression (`where ({i} <) && ({i} < 3)`) is refused when the program is built, ``the predicate `({i} <) && ({i} < 3)` is no expression: expected expression, got `)` …``, where a source the build could not evaluate failed each time it opened, ``comprehension filter '…': parse error …`` | a program whose predicate never parsed | write the predicate |
| A module body that binds a name twice is refused naming the binding, ``module 'r_c' (line 2): its body binds `b` twice, at line 4, col 5 and at line 5, col 5; a name is bound once in a scope``, where it was ``duplicate node name: '__r_c_1_b'``, the node of the inlined body | a tool or a test that matched the old text | match the new text |
| A superfuzzer run turns on downstream panic reporting (`set_panic_reporting_downstream(true)`) and keeps the panic hook quiet while a combination's check runs, so it prints its plan, a progress line every five seconds, its summary and its violations; a panic that escapes a check is a violation of its combination with the panic's message, where it ended the run | a developer reading a superfuzzer's output | nothing |
| A comprehension source's expression evaluated while a program runs (a `fold`, a producer, a `for` statement when its traversal opens, a tile's `@for` when it renders) is built once, each operand an input of its value's type, and each evaluation writes the operands and pulls ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.5), where each `u64`, `f64` and string operand was written into the program as its literal and the program built again for each value: a fold over `vec_tail(vals, 3 + cycle % 2)` cost about 775,000 instructions per cycle on every engine and costs about 13,200, 10,400, 9,900 and 9,900 on the interpreter, the closure tier, native and pure native, its text read once (the next row). An operand a constant parameter of a node reads (`clamp(5.0, {x}, 10.0)`, `regex_match(s, {pattern})`) and a `u64` negated where it stands (`-{n}`) are the literals of their values as before, so the values are the same; any other operand is typed as its wire, so `fib({n} + -1)` over a `u64` is refused, ``'3 + -1' is refused: line 2, col 8: `(3 + (-1))` is over a u64 and an i64, …``, as `n + -1` is in a binding, where the literal `3` read as the `i64` the sum needed. A host's evaluation (`evaluate_spec`, `eval_const_expr`, `evaluate_for_iteration` and the rest) and the build's evaluation of a source over constants write every such operand as its literal, as before | a program whose source expression mixes a `u64` operand with an `i64` literal | write `fib({n} - 1)`, or convert the operand, `to_i64({n}) - 1` |
| A `fold`'s program reads each source's text once, when it is built, into the form the comprehension's evaluator would read it as on every evaluation (a name, a projection, a range, a named generator, an expression; [comprehension_forms.md](../design/comprehension_forms.md) §3.1.5), and each evaluation runs from that form: a fold over `vals[1..4]` costs about 11,100, 8,900, 8,500 and 8,500 instructions per cycle on the interpreter, the closure tier, native and pure native, where it cost about 26,100, 23,700, 23,700 and 23,700, and one over `vals` about 11,900, 7,200, 6,500 and 6,500, where it cost about 14,700, 10,000, 9,300 and 9,200. The values, the refusals and the clause yields a host reads (`ClauseYield`) are the same; an evaluation that is not reported no longer writes each clause's text | nobody | nothing |
| A placeholder inside a comprehension source's expression reads exactly as the bare name does, and the names beside it are read as they are without it ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.5): `sum_of(for x in vec_tail(vals, {n}), map: x)` sums the last `n` values of `vals`, where it summed nothing, because `vals` beside the placeholder was never read; so do `vals[{lo}..{hi}]`, `vec_tail(vals, {n} + 1)` and a member path `{rec.n}`, in a `fold`, a reducer, a producer, a `for` statement and a tile's `@for`, for a wire, an extern, an input, a `const`, a `for` body's element, a module's parameter and a parent's name in a scope module. A bare name after a slice's `..` is a name of its own (`vals[lo..hi]`, which yielded nothing in a source); a composed name (`{t_{n}}`) in a `fold` or a producer reads every wire of the scope it can spell, where it read None; a `for` statement, a producer, a `fold` and a tile in a scope module read the parent's names, where each was refused with V3, bare or as a placeholder; and a tile's `@for` over a named generator with a bare argument (`fib(n)`) builds, where it was refused as ``unknown function: 'fib'``. A name read beside a placeholder that nothing binds is refused at build, ``V3: `xz` read by clause 'x' in `vec_tail(xz, {n})` is bound neither by the comprehension nor by the scope it is evaluated in; did you mean `x`?``, where the source yielded nothing. Such a source takes the form a fold reads its bare text by: `vec_tail(vals, {n})` costs what `vec_tail(vals, n)` does, about 11,500, 9,200, 8,700 and 8,600 instructions per cycle on the interpreter, the closure tier, native and pure native, where it cost about 387,000 on each to yield nothing | a program that read a placeholder inside a source's expression, or a tile over `fib(n)` | nothing; a program that relied on the empty result reads the values now |
| A division by a `0` that reaches its node while a program runs answers None ([comprehension_forms.md](../design/comprehension_forms.md) §10.7.0): `[10 / {n}]` at `n` 0 has the one element None, and `0..(10 / n)` yields nothing, as a range whose bound or step is None now does, where each cycle `n` was 0 was refused with ``'10 / 0' is refused: line 2, col 13: u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist``. The build still refuses the expression over a `const` 0 | a program that relied on the refusal | guard the divisor, `value_if(n > 0, 10 / n)`, or expect nothing |
| A node that fails on a value a source's expression read while the program ran fails that evaluation with `EmbeddingError::RunValue`, ``'to_i64(18446744073709551615)' could not be computed: to_i64: value 18446744073709551615 exceeds i64::MAX …``, under the clause, where it was `BuildValue`, ``… could not be computed at build: …``, of the program built for that value. `EmbeddingError` is `#[non_exhaustive]`, so a match with a wildcard arm compiles as before | a tool or a test that matched the old text, or a host that names every variant | match the new text; handle `RunValue` |
| A `where` predicate a program evaluates (a `fold`, a `for` statement, a producer or derivation either reads, a tile's `@for`, in a module body or a `for` body) builds each of its expressions once, when the comprehension is built, each operand (a tuple's element, a scope's name) an input of its type, and keeps its kernel across tuples and evaluations in the fold's program, the traversal or the tile's projection ([comprehension_forms.md](../design/comprehension_forms.md) §10.7.0, §10.9.1), where each `u64`, `f64` and string operand was written into the expression as its literal and the expression built again, or found in the process's cache, for each value, with a fresh predicate on every evaluation. Release build, instructions per cycle on the interpreter, the closure tier, native and pure native: a fold over `0..100 where {i} % 3 == 0` 315,000, 319,000, 311,000 and 316,000, where it cost 868,000, 874,000, 866,000 and 863,000; over `0..10000` with the same predicate, more values than the process's cache holds, 31,300,000, where it cost 2,930,000,000, a compile per value every cycle; over a five-element list `where {x} * 2.0 > 5.0` 29,500, 27,200, 26,800 and 26,700, where it cost 59,600, 57,400, 56,700 and 56,500; a `for` statement over `0..{n} where {k} % 3 == 0` about 67,500 per opening, where it cost about 118,000; a tile's `@for` with the same predicate about 58,500 per render, where it cost about 120,000. A predicate that is only comparisons of elements and literals compiles nothing, as before, and is parsed once rather than on each evaluation: over the list `where {x} > 2.0` 19,600, 17,200, 16,900 and 16,700, where it cost 24,100, 21,600, 21,100 and 20,900. The selected tuples are the same, but for the rows below | nobody | nothing |
| A `where` predicate's expression that calls an unknown node, has a type error over its operands' types, or divides by a `0` it writes, is refused when the program is built, naming the statement and the predicate, `` `fold(for i in 0..3 where {i} + -1 > 0, …)` at line 2, col 6: predicate `{i} + -1 > 0`: '{i} + -1' is refused: line 2, col 8: `({i} + (-1))` is over a u64 and an i64, …``, where the first tuple that reached it failed the traversal, or panicked the fold, while the program ran. An operand is typed as its wire: `{i} + -1` over a `u64` element, which the literal `2 + -1` computed in `i64`, is refused as `i + -1` is in a binding; `{x} * 2` over an `f64`, `{i} * {t}` over a `u64` and an `f64`, `{s} + 1` over a string and `-{i}` over a `u64` compute what they did. A host's evaluation of a comprehension (`evaluate_spec`, the evaluators of `iteration::comprehension::runtime`, a coordinate stream) writes each operand as its literal and computes what it did | a program whose predicate failed every run, or relied on a literal's typing | convert the operand (`to_i64({i}) - 1`), or write `{i} - 1` |
| A division by a `0` that reaches its node in a `where` predicate a program evaluates is None, and the tuple is not kept, as a tuple whose element is None is not (none_semantics.md Rule 1): `fold(for i in 0..6 where 10 / ({i} % 3) > 3, …)` keeps `1, 2, 4, 5`, where the build of `10 / 0` was refused and the fold panicked, ``comprehension filter '10 / ({i} % 3) > 3': '10 / 0' is refused: …`` | a program that relied on the refusal | guard the divisor, or expect the tuple dropped |
| A `where` predicate's run-time error names its expression with each operand's value written in place of its placeholder, ``comprehension filter 'clamp(5.0, {t}, 10.0) > {x}': 'clamp(5.0, 11.0, 10.0)' is refused: …``, on every surface, where it showed the operand's internal name, `'__operand_0 / 0'`; a node that fails on a value at run time in a predicate a program evaluates is `EmbeddingError::RunValue`, ``'to_i64(18446744073709551615)' could not be computed: …``, inside `RuntimeError::FilterEval` | a tool or a test that matched the old text | match the new text |
| A placeholder of a record member's path in a `where` predicate reads the member's wire, as the bare path does in a binding and the placeholder does in a source ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.5, §10.9.1): `sum_of(for x in vals where {x} > to_f64({b.lo}), map: x)` sums what `{b__lo}` selects, where it was refused with ``V3: `b` read by predicate `{x} > to_f64({b.lo})` is bound neither …``; so do `{x} > {b.lo}`, `{x} * {b.hi} > 6`, `{x} in [{b.lo}, 5]` and a nested member `{deep.inner.a}`, in a `fold`, a producer, a `for` statement and a derivation's `where`s, over a record of the program, a module's record parameter and a `for` body's outer record, at the same cost per tuple as `{b__lo}`. A member the record lacks, or a base that is no record, is refused at build, ``predicate placeholder `{b.nosuch}`: `b` has members `lo`, `hi`, and no member `nosuch` ``; a tile's `@for` predicate, which sees only its elements, refuses `{b.lo}` as it refuses `{b__lo}`. With it: a `for` statement's predicate reading a record member's wire (`where {x} > {b__lo}`) reads it when the traversal opens, where it read None and kept no tuple; a producer in a `for` body reads the outer record's member in its source and predicate, where it was refused with V3; a derivation's `where` in a `for` body reads the names of the scope around the body, where it was refused with V3; and a module body's derivation `where` has its placeholders of the module's parameters and bindings renamed as an inline comprehension's are, so a source's or a derivation's `{b.lo}` over a module's record parameter reads the member, where it was refused. A source's member placeholder the scope has no wire for is refused for the same reasons, ``source placeholder `{b.nosuch}`: `b` has members `lo`, `hi`, and no member `nosuch` ``, where V3 named the wire, ``V3: `b__nosuch` read by clause …``; and a predicate that is no expression names its placeholders as written, ``… is no expression: expected end of expression at line 1, col 18, got `{x}` ``, where it named the operand it bound them to, `` `__operand_1` `` | a program that wrote the wire, or relied on the refusal or on the tuples a `for` statement's predicate kept; a tool that matched the old text | nothing; write the member's path; match the new text |
| A type mismatch, a refusal of a node's input and a run-time failure name a record member's wire as the program writes it, ``` 'p_pr.min' (identity)  ──(vec_f64)──▶  input 0 of `sum(p_pr.min)` … ```, where a type mismatch named the wire it is held under, `'p_pr__min' (identity)`; every such sentence names a wire through one rule, which shows a member with dots and never a name the compiler made | a tool or a test that matched the old text | match the new text |
| A refused `fold` whose function argument, written as an expression, reads a member of a record element's member names the expression as written, ``its function `r.a.m`: `r.a.m` at line 4, col 67: `r.a` is a f64, not a record, …``, where it named the element's member column, ``its function `r__a.m` `` | a tool or a test that matched the old text | match the new text |
| The statement superfuzzer holds a mutant that builds and whose node fails when it is read (a strict zip over a wire of another length than its sibling's) to the rule a traversal that fails when it opens is held to: the failure, polydat's attribution of the node, is a sentence, and every engine reports it with the oracle's text, where it was a violation, ``the oracle panicked``; a panic of the build, or one that is no node's failure, is a violation as before | a developer reading a superfuzzer's report | nothing |

## Part 3: new capabilities

- **A list of values computed per cycle** ([polydat_grammar.md](../design/polydat_grammar.md)
  §2.5, [type_system.md](../design/type_system.md) §1.7.3). A list
  literal with an element that is not a literal, `[n, b + 1, 3]`, is the
  list of its elements per cycle, where it was refused. It is typed as a
  constant list is, over its elements' types: `vec_bool` of `bool`s,
  `vec_str` of strings, and of numbers the list of their operator family,
  `vec_f64` beside a float, `vec_i64` when one is signed, `vec_u64`
  otherwise; mixing kinds, and a `u64` the build does not know beside a
  signed integer, are refused as for an operator. It lowers to
  `vec_of_u64`, `vec_of_i64`, `vec_of_f64`, `vec_of_bool` or
  `vec_of_str`, which a compiled engine runs in place: the step writes
  the elements into storage it keeps and allocates nothing per cycle
  after its first. A literal of literals stays a constant the build
  folds. `stability_profile(vec_tail(rates, n), [n], …)` takes the scale
  `[n]` per cycle, since `scales`, like `samples` and `timestamps`, is a
  wire of the node; a scale list that is not one the node takes (empty,
  not ascending, below `buckets`) makes every member `None` when it
  runs, as any computed argument with no answer does
  ([library_catalog.md](../design/library_catalog.md), "Stability over
  several scales").
- **Indexing and slicing** ([polydat_grammar.md](../design/polydat_grammar.md)
  §6.4). A postfix `x[i]` is `vec_at(x, i)`, and `x[lo..hi]`,
  `x[lo..=hi]`, `x[lo..]`, `x[..hi]` are `vec_slice(x, lo, hi)`, over any
  list-valued expression: a name, a call, a record's member
  (`p.stable[0]`, `stability_profile(w, [6]).center[0]`), a list literal,
  another index or slice. An element past the end is `None`, as
  `vec_at` answers; a slice holds the elements of its range the list
  has, so `x[2..10]` of five elements is the last three. A `[` indexes
  only on the line of what it follows, and `..` between brackets is the
  range.
- **A list's slice, tail and last element.** `vec_slice_<t>(v, lo, hi)`,
  `vec_tail_<t>(v, n)` (the last `n`, or all of them when fewer) and
  `vec_last_<t>(v)` (`None` for an empty list), for every list lane `u64`,
  `i8`, `i16`, `i32`, `i64`, `f16`, `f32`, `f64`, `bool` and `str`, with
  the one names `vec_slice`, `vec_tail` and `vec_last` resolved by the
  list's lane ([library_catalog.md](../design/library_catalog.md), "One
  name per operation"). A slice and a tail are views of their list's
  storage on the interpreter, copying nothing, and copy into storage the
  step keeps on a compiled engine, allocating nothing once warm.
  `SliceArc::slice(lo, hi)` is the view, and
  `derive_support::{sub_list_slot_kit, list_of_slot_kit, SubList,
  slice_bounds, tail_bounds}` the kits and the one bounds rule, for a
  host's node that cuts or makes a list.
- **`any_of` and `all_of`** ([library_catalog.md](../design/library_catalog.md),
  "Reducers"): whether the map, a `fn(...) -> bool`, is `true` for some
  tuple of the comprehension, `false` of none, and for every tuple,
  `true` of none, a `None` sample skipped as every reducer skips one.
  Their steps are `any_step` and `all_step`.
- **Streams and carried folds** ([carried_folds.md](../design/carried_folds.md)
  §2 to §3.10; the examples `examples/streams_basics.polydat`,
  `streams_carried.polydat`, `streams_sliding.polydat`,
  `streams_segments.polydat` and `streams_windowed_rule.polydat`, each
  with the host's script and every value it states checked by
  `tests/stream_examples.rs`). `extern rates: stream(f64, keep: 150)`
  declares an input the host appends to with `Kernel::append` (a list of
  the element type, or one value), `append_columns` (a stream of a record
  type, one list per member) and `append_streams` (several streams as one
  write); read as a value it is the list of its newest `keep` elements,
  and `stream_count(rates)` and `stream_ended(rates)` read its count and
  ended flag. A `fold` whose source is a stream folds its whole history
  and carries its accumulator across appends: each append folds the new
  elements once, on the kernel's engine, and a read is a read of slots,
  exact against `fold` over the history in a list, bit for bit, on every
  engine and provenance mode however the reads interleave. Its start and
  functions read constants alone (a `const` restarts it at `Kernel::init`).
  `last: N` folds the newest `N`, refolded per append or carried with an
  `unstep:` and refolded every `N` (`welford_unstep`, `kahan_unstep`,
  `count_unstep` in `reducers.polydat`). `split:` cuts the stream into
  segments, a function of the arriving element's names, `prev`,
  `first`, `acc`, `n` and `pos` answering a `bool`, its trigger element
  opening the next segment, `split: false` leaving every close to the
  host's `Kernel::close_segment`; the fold's binding is then the stream
  of its segments' products, `keep:` of them kept, read as lists
  (`phases.mean`), `stream_open(phases)` its open segment, and a fold over
  it advances in the same write (a cascade). A clause over a stream of
  records (`for s in samples`) reads `s.rate`; a tuple clause zips
  streams as their counts grow. `Kernel::end_stream` and `end_streams`
  close every open segment holding an element as its last product, down
  the cascade, and an ended stream refuses writes until `reset_inputs`,
  which empties every stream. A failing step refuses the whole write,
  which writes nothing. A fork copies its kernel's streams. Issue #3's
  rule over a stream is `examples/streams_windowed_rule.polydat`. An
  append of one element costs the fold's step for it and a fixed part
  of a few thousand instructions, mostly the puts of the stream's slots:
  each carry keeps its body kernels and constants open across appends,
  the kept lists are views of a buffer the stream appends to in place,
  so a list a reader holds stays as it read it, and a warm append
  allocates nothing (carried_folds.md §4.1, §6.1, §14).
- **Shared streams across kernels** ([carried_folds.md](../design/carried_folds.md)
  §3.10.2, §3.11, §3.13; [scope_model.md](../design/scope_model.md)
  §6.3; the examples `examples/streams_shared.polydat`,
  `streams_writers.polydat` and `streams_fibers.polydat`; the tests
  `tests/shared_streams.rs`). `shared xs: stream(T, keep: N) := []` is a
  stream that is a register of the scope that declares it: its kept
  lists, count, ended flag and the state of every fold over it,
  segments and cascades included, are one state, which every fork of the
  scope and every kernel built under it (`bind_under`,
  `instantiate_under`, `spawn`, at any depth) reads live through the
  `shared` cells it is published to. The declaring kernel appends to it,
  closes its segments and ends it directly. Every other kernel attached
  to it appends through an outbox of its own: `commit_write_throughs`
  publishes the outbox and applies it at once, as one write through the
  scope's folds, returning a refusal as `WriteThroughError::Stream`, and
  the kernel's drop publishes it running nothing, applied by the next
  read or write of the stream by any kernel. Each contribution is
  applied exactly once and atomically, a failing one not at all
  (`StreamInfo::failed`), in an order nothing fixes, so a fold over a
  stream several kernels write answers the same whatever the order only
  when it is commutative and associative, which polydat does not check.
  After the declaring kernel's `end_stream`, a commit's contribution is
  refused and a drop's discarded and counted, read as
  `stream_dropped(xs)` and `StreamInfo::dropped`. A writer's append
  takes no lock and no shared atomic; a clean read of a fold over a
  shared stream costs what a read of a `shared` register costs. A drop
  during a panic's unwinding publishes too.
- **A child's segments feed its parent's stream**
  ([carried_folds.md](../design/carried_folds.md) §3.11.6; the example
  `examples/streams_child_segments.polydat`; the tests
  `tests/child_segments.rs`). In a kernel built under a scope that
  declares `shared samples: stream(T, …) := []`, on any path
  (`bind_under`, `instantiate_under`, `spawn`, at any depth), a binding
  `samples := fold(for x in local, step, init, split: …)` over a stream
  of the kernel's own (an `extern` its host appends to, or a product
  stream of another of its folds) feeds the scope's stream: each product
  its segments close goes to its outbox as it closes, published at its
  commit and at its drop, and the end of its scope (its drop,
  `release_child`) contributes its open segment, if it holds an element,
  as the accumulator already computed, with no step run; ending its own
  stream closes the segment as any end does, and the next commit
  publishes it. The products are of the stream's element type, refused
  otherwise at a module's build and at the binding, naming both types; a
  distributed stream is not fed. A fork of a feeding child copies its
  open segment and leaves contributing it to the original: its own
  segment starts at its first write, so every element arrives once. A
  scope module's build no longer rewrites a binding named as a `shared`
  stream as a write-through.
- **Distributed streams** ([carried_folds.md](../design/carried_folds.md)
  §3.12; the example `examples/streams_distributed.polydat`; the tests
  `tests/distributed_streams.rs`). `shared xs: stream(f64, distributed:
  true) := []` is a `shared` stream whose every fork and every kernel
  built under the scope, at any depth, has an instance of its own: an
  append folds into it at once, on that kernel alone, and its commit or
  drop sends the accumulation since the last to the kernel above it,
  which combines it at its own commit, or to the scope. Its folds are
  written as a lift (`map:`), a combine (the step) and an identity
  (`init`): `fold(for x in xs, f64_add(_, _), 0.0)`, `fold(for x in xs,
  welford_merge, welford_init(), map: welford_of(x))`. A kernel whose
  program reads a fold's value by name (`extern total: f64`) reads its
  own subtree's. The library gains `welford_of`, `welford_merge`,
  `kahan_of`, `kahan_merge`, `extremum_of`, `min_merge` and `max_merge`
  (`reducers.polydat`). Refused: a step that does not combine two
  accumulators, `last:`, `unstep:`, `split:`, `keep:` on a fold over it
  or on the stream, a zip with another stream, and `distributed: true`
  on a stream that is not `shared`. A median or a quantile does not
  distribute; a float combine's last bits depend on the order.
- **A map written as an expression may answer a record**: `map:
  welford_of(x)`, for a step that takes the record, is the function the
  hole form `map: welford_of(_)` is, where it was refused with
  ``probe produced no output``.
- **A fold's function as an expression** (Part 2): `map: s.rate`,
  `map: x * scale`, `step: acc + x`, `split: x < 0.5`, the function of
  the element names it reads, other names of the scope taken as filled
  arguments.
- **A carry's functions by name over records**
  ([carried_folds.md](../design/carried_folds.md) §3.4.1, §3.8). Over a
  stream of records (`for s in samples`) a map, a step and a split
  passed as a module or a partial application take the element's
  record, as the short form reads it: `map: rate_of` with
  `rate_of(s: Sample)`, `split: phase_changed` with
  `phase_changed(cur: Sample, prev: Sample)`. Over a tuple clause
  `for (r, t) in (rates, times)`, `cur`, `prev` and `first` are the
  record of the elements by their names (`crossed(cur: RT, prev: RT, span:
  i64)`, `rate_of(cur: RT)`), and the short form reads `cur` too
  (`map: cur.r`). Each answers what its short form answers, on every
  engine.
- **A module output of a stream type and the segmenting reducers**
  ([polydat_grammar.md](../design/polydat_grammar.md) §12.1,
  [library_catalog.md](../design/library_catalog.md), "Reducers").
  `-> (w: stream(Welford))` is a module's one output, bound in its body
  to a `fold` with `split:`; the call's target is the product stream,
  read, counted and closed by its name. `welford_segments`,
  `kahan_segments`, `count_segments`, `min_segments`, `max_segments` and
  `ewma_segments` (`reducers.polydat`) take a source, a map, a split
  (`false` leaves every close to the host) and `keep`. A fold's `keep:`
  and `last:` take any integer the build knows, a `const` or a module
  parameter given one, where they took a literal alone. A short form of
  a split written in a module's body (`split: n == 2`) reads the split's
  names, not the body's.
- **`StreamRef` and the `_at` writes** ([carried_folds.md](../design/carried_folds.md)
  §5.5). `Kernel::stream_ref(name)` resolves a stream once, and
  `append_at`, `append_columns_at`, `close_segment_at` and
  `end_stream_at` write through it, on its kernel, a fork and every
  kernel of its program; on a kernel of another program each is refused
  with ``the reference was resolved on a kernel of another program``
  (`StreamRefusal::OtherProgram`) and writes nothing. A host cannot make
  one, and an `ExternRef` or a `CoordinateRef` is no `StreamRef`
  (`tests/ui/reference_seal/`).
- **`polydat run --append NAME=FILE`** feeds an input stream from a file
  as the run proceeds: one element per line (a record's members in the
  order its type declares them, separated by commas or spaces), the next
  `--append-per-cycle N` (1 by default) appended before each cycle's
  pull. `--close NAME=K` closes a product stream after every `K`-th
  cycle's appends, and `--end-streams` ends every input stream at the
  first cycle with nothing left to append. Each `examples/streams_*.polydat`
  states the command that runs it, with its data files beside it, and
  `tests/binary_run.rs` checks the rows it states.
- **A fold over an enclosing scope's stream in a scope module** is
  refused, as in a `for` body, on every path that builds a module under
  a parent (`SubcontextBuilder::under`, a typed root's builder,
  `PolydatMatter::build_under` from source and from statements): ``its
  source reads `xs`, a stream of the scope around this one``, where a
  scope module was refused with a V3 refusal of the name.
- **A fold over zipped list wires.** `for (s, c, k) in (p.stable,
  p.center, [6, 12, 24, 48, 120])` zips a record's members and a list
  literal, and `for x in rates[1..3]` and `for x in vec_tail(rates, n)`
  cut a source, in a fold, a reducer and a `for` statement alike (Part
  2).
- **A record's member as a clause source** ([for_traversal.md](../design/for_traversal.md)
  §3.3, "A record's member as a source"). `for k in rec.xs`, whole, and
  `rec.xs[1..]` or `vec_tail(rec.xs, 3)` inside a source expression,
  are list sources like any other list wire, in a `for` statement, a
  producer, a `fold`'s source and a tile's `@for`, at the top of a
  program and in a body, on every engine. They were refused, the first
  as the projection of a cursor (``source `rec.xs`: `rec` is not a cursor
  in this scope, so it has no `xs` projection``), the second as a
  projection read inside a source expression (Part 2).

## Part 4: known issues

- **A fold over a distributed stream takes no `split:`** (carried_folds.md
  §14), and a kernel combines what the kernels under it sent at its own
  commit, so its view lags their commits until then. A `for` body or a
  scope module reads its parent's stream as the list it keeps, and a
  fold there over the stream is refused (Part 3).
- **A kernel built under a scope writes the scope's `shared` stream by
  appending alone.** A binding of it named as the stream, whose
  segments' products would be its contribution (carried_folds.md
  §3.11.1), is not built; the kernel cannot read `stream_count` of the
  scope's stream, and reads its kept list as an `extern` of the list's
  type.
- **A contribution a read applies and that fails is counted, not
  raised** (`StreamInfo::failed`); the commit that applies one returns
  it.
- **A stream's write copies its kept lists.** Each append puts every
  kept list it reached as a new list value, `O(keep)` per append, on
  every engine; a per-element transition runs its fold's body through
  the same body kernels and rounds as `fold`, and a split, an inverse
  step and a re-anchor run per element.
- **A split, an inverse step and a map of a carry run over typed values
  per element** where they read the accumulator or close segments; a
  growing carry's batch runs through the fold's rounds.
- **`polydat run --append` feeds one kernel.** A run that feeds, closes
  or ends streams runs one fiber over a program with no top-level `for`;
  a sweep, `--fibers N` and a traversal are refused with ``--append,
  --close and --end-streams write the streams of one kernel``.
- **`any_of` and `all_of` visit every tuple.** A fold has no early
  exit, so neither stops at the first tuple that decides it; each costs
  the comprehension's length, as every reducer does.
- **A filter holds its survivors.** Each tuple of a filter's input is
  made as a tuple of named values and tested, and each survivor is
  copied, on every evaluation; a predicate's comparison of elements and
  literals costs about 600 instructions a tuple, and an expression the
  language evaluates about 3,000, most of it the kernel's take and
  return and the writes of its operands (Part 2). An expression whose
  text depends on its names' values (a composed placeholder, one inside
  a string or beside a larger token) is bound from its text on each
  tuple.
- **A scope module reads no record of its parent.** A member of the
  parent's record is refused in the module, bare in a binding (`y :=
  b.lo`) and as a predicate's placeholder (`where {x} > {b.lo}`) alike,
  with ``` `b` is neither a record nor a cursor in this scope, so it has
  no `lo`, and no scope around it declares a cursor `b` ```.
- **A predicate's expression that reads no operand is built when it is
  evaluated.** `where {k} == {k} && 1 / 0 > 1` and an expression over an
  element whose type is `dyn` (the tokens of a string wire) are refused
  by the first tuple that reaches them, not when the program is built;
  and the predicate of a producer nothing reads is never built.
- **A fold over a list wire opens its comprehension per evaluation.**
  The source's values are read through the comprehension's evaluator
  each time the fold runs, not through the rounds a range folds in. The
  source's text is read once, when the fold's program is built, and its
  expression's kernel kept (Part 2), so what is left is the opening: on
  the release build, a fold over a five-element list wire costs about
  11,900, 7,200, 6,500 and 6,500 instructions per cycle on the
  interpreter, the closure tier, native and pure native, over
  `vals[1..4]` about 11,100, 8,900, 8,500 and 8,500, and over
  `vec_tail(vals, 3 + cycle % 2)` about 13,200, 10,400, 9,900 and 9,900
  ([performance.md](performance.md), "What a fold's source costs"). A
  source whose text holds a placeholder that substitutes text or stands
  inside an expression (`pre_{size}`, `0..{n}`, `fib({n})`), a list in
  brackets, a set operator, a sequencer and a partition call are still
  read from their text on every evaluation, and so is every source of a
  `for` statement and of a tile.
- **`clamp` takes its bounds as constants.** A bound computed per cycle
  is `min(max(x, lo), hi)`, over wires; `clamp(x, 6, vec_len(rates))` is
  refused because `max` reads an extern.
- **There are no bare `len`, `last`, `tail` or `ceil`.** One name per
  operation: `vec_len`, `vec_last`, `vec_tail`, and `ceil_u64` for the
  ceiling of a float as a count.
- **Pure native cannot carry a profile that settled nowhere.**
  `stability_profile`'s `settled_scale` and `settled_value` are `None`
  then, and pure native fails by the node's name, as in 0.18.0; the rule
  answers on every other engine. 0.20.0 answers it on pure native too
  ([Porting to 0.20.0](porting_to_0_20_0.md), Part 2).
- **The interpreter allocates the list a computed literal hands on**,
  four allocations per evaluation, and a native cone on the interpreter
  decodes a list it makes or cuts where it hands it to the interpreter.
  The compiled engines allocate nothing per cycle for either.
- **`x[i]` and `x[lo..hi]` are the calls they spell.** A program that
  defines a module named `vec_at` or `vec_slice` calls it by the
  postfix, as by the call written out; `x[lo..=hi]` with `hi` at
  `u64::MAX` wraps to the empty slice, as `hi + 1` does.

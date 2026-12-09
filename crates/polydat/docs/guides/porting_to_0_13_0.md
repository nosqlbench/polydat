---
type: guide
title: Porting to 0.13.0
timestamp: 2026-12-02
description: "The 0.13.0 release notes as a host reads them, covering every change since 0.12.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues."
tags: [release, host]
---

# Porting to 0.13.0

This guide covers porting a host from polydat 0.12 to 0.13.0. It lists
every change a host sees between 0.12.0 and 0.13.0, and the
correction 0.13.1 makes. The changes in 0.12.0 are in
[Porting to 0.12.0](porting_to_0_12_0.md).

The release makes one thing true that a host builds on:

- **A placeholder that is a whole operand reads a value.** In a
  comprehension, `{name}` standing as a whole source, a whole list
  element, or a whole operand of a predicate's expression reads the
  value `name` is bound to, with its type, exactly as the bare name
  does. A placeholder that is part of a larger token, or inside a
  quoted string, substitutes text
  ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.5).

## Part 1: what stops compiling

Nothing that compiled under 0.12 stops compiling, in Rust or in a
program.

## Part 2: what changes quietly

Every row is a comprehension a host evaluates or a program writes
(`for` sources and `where` predicates). Under 0.12 each of these
placeholders wrote the value's text into the source, which was then
read as source, so a value could change type or be read as syntax.

| Change | Who notices | What to do |
|---|---|---|
| `x in {name}` yields what `x in name` yields. A `str` bound to `30m` yields the string `30m`, where 0.12 yielded the number 0.03 (`30m` read with the milli suffix); a `str` bound to `7` as a list element `[{name}]` is the string `7`, where 0.12 gave the integer 7 | a comprehension whose element changed type because its value's text read as a number, a bool or an SI-suffixed number. The element's type is now the declared type of what it reads | nothing where the declared type is the one wanted. Where the number was wanted, declare the value as a number, or convert it in a binding |
| A composed name as a whole source or element, `{load_timeout_{size}}`, is read as a reference once its leaves are composed, and keeps the value's type | the same, for a name computed from an earlier element. 0.12 gave each tuple the type its value's text happened to read as, so one clause could yield a float for one tuple and a string for the next | nothing: every tuple now has the declared type |
| A whole-source placeholder whose value holds source syntax is not expanded. With `spec` bound to the string `0..10`, `fib(5)` or `[a, b]`, `x in {spec}` yields the string's tokens, as `x in spec` does, where 0.12 read the text as a range, a generator call or a list | a host that passes a whole source expression in a string value and names it with `{spec}` alone | write the syntax in the source and pass its parts: `x in fib({n})`, `x in [{a}, {b}]`. A string holding a comma, semicolon or space separated list is unchanged: it yields its tokens either way |
| `[{name}]` is the value, whole, as `[name]` is. A string bound to `a, b` is the one element `a, b`, where 0.12 wrote the text in and read the list `[a, b]`, two references | a list element that relied on a string value spreading into several elements | spread it: `[{name}…]` yields the string's tokens |
| In a predicate's expression, a placeholder that is a whole operand is the value it reads. `regex_match({size}, "^1m$")` tests the string `size` is bound to, where 0.12 wrote `regex_match(1m, "^1m$")`, read `1m` as 0.001, and kept no tuple without a diagnostic | a predicate that passed a string element or string value to a call unquoted. Under 0.12 it kept nothing or failed to parse; it now evaluates | nothing. `regex_match("{size}", "^1m$")`, the form that worked under 0.12, is unchanged |
| A wholly quoted source that holds a placeholder substitutes inside its quotes: `t in 'x_{size}'` yields `x_1m`, and `t in "a_{x}, b_{x}"` yields two tokens, as §3.1.3 says. 0.12 yielded the text with the placeholder unread, `x_{size}` | a comprehension with a placeholder inside a quoted source | nothing where the substitution was intended. For literal braces, escape them: `'x_\{size\}'` yields `x_{size}`. An escaped brace in a quoted source is now written as the brace whether or not a placeholder stands beside it; 0.12 kept the backslashes |
| The source parser gives a quoted source that holds a placeholder as `Source::Generator`, holding the text, where 0.12 gave `Source::Literal`. One that holds none is a `Literal` as before | a host that matches on the `Source` of a parsed comprehension, or reads `names_read()` or a cardinality hint for such a source: the placeholder's name is now a name the source reads, and the cardinality is known at run time | handle `Generator` for these sources |
| A quoted source that holds a placeholder reads a name, so it is checked and refused as any source that reads one is. The name check (V3, `unresolved_names`) reports a name it reads that nothing binds: refused under `Mode::Strict`, and otherwise a warning with the source yielding nothing. A coordinate stream refuses one that reads an earlier element (`t in 'x_{size}'`) or a name only the enclosing scope has, with `ValidationError::ContextRequired`, since only a traversal binds those. 0.12 compiled all of these as the literal text, braces included | a host that compiles such a comprehension to a stream (`CompiledComprehension`), or runs the name check on it | traverse it with `for`, which binds the names, or escape the braces if the literal text was meant |
| `pre_evaluate_clause` reads a whole-source placeholder by the same rule, from the probes, the parent kernel and the workload params in that order | a host that infers an element's type at synthesis from it: the type now matches what the run time binds | nothing |
| Under 0.13.0 only, `pre_evaluate_clause` reads a bracketed list as text, so it infers another type than the traversal binds for a list element that is a whole placeholder (`[{load_timeout_1m}]` infers the number 0.03 where the traversal binds the string `30m`), and takes a bare element for its own name (`[count]` infers the string `count`). 0.13.1 corrects this: it reads each element as the traversal does, a bare name (§3.1.4) and a whole placeholder (§3.1.5) as the value they refer to, whole. The bare-name case predates 0.13.0 | a host that declares an element's slot from the inferred type, for a clause whose source is a bracketed list with such an element: under 0.13.0 the write at run time is refused with a type mismatch | update to 0.13.1 |

One more correction, outside comprehensions, is in 0.14.0
([Porting to 0.14.0](porting_to_0_14_0.md)). Through 0.13.1 a native
cone numbered its output ports in an order that differed from one
compile to the next, so `PolydatProgram::resolve_output` gave the same
output of the same cone a different port in each compile, as
`polydat explain … outputs` showed. The ports are now numbered in node
and port order, the same every time. A pull by name was never
affected; a host that kept a `(node, port)` pair from one compile and
used it against another was.

Unchanged: a placeholder that is part of a larger token (`pre_{size}`,
`{n}k`, `{a}.{b}`), a placeholder inside a quoted string anywhere, a
predicate's comparison operands (`{size} == "1m"`), a name nothing
binds (still an unresolved placeholder, reading None), and call
arguments in a *source* (`x in matching_profiles({ds}, "p")`), which
substitute text as before.

## Part 3: new capabilities

- **A typed reference by a computed name.** `{a_{b}}` as a whole
  source, list element or predicate operand reads the name its leaves
  compose to, with the value's type. A bare name has no composed
  form, so before this a computed name could only be read as text.
- **`polydat::kernel::interp::whole_placeholder(text)`** tells a host
  whether a text is one placeholder and nothing else, and
  **`interpolate_operands(text, lookup)`** interpolates an expression
  with whole operands written as typed literals, for a host that
  evaluates expressions of its own by the same rule.

## Part 4: known issues

- **A call argument in a source substitutes text.** `x in f({name})`
  writes the value's text as the argument, so a string argument is
  quoted by the author, `f('{name}')`. Only a predicate's expression
  reads a whole call argument as a value. The source forms read their
  arguments as text themselves (ranges, generators, sequencers,
  partition calls), so the rule does not reach them yet.
- **A whole operand that is not a string, a number or a bool is
  written as it displays.** A vector or JSON value as a whole operand
  of a predicate's expression is text, as under 0.12.

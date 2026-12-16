---
type: guide
title: Porting to 0.18.0
timestamp: 2026-12-16
description: "The 0.18.0 release notes as a host reads them, covering every change since 0.17.0: an embedded evaluation's error names its cause, a value the build could not compute and a call the compiler refuses no longer reading as a parse error, a for clause whose expression fails reports that failure without a literal-list hint, and a failure reported downstream reaches the host once; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.18.0

This guide covers porting a host from polydat 0.17.0 to 0.18.0. The
changes in 0.17.0 are in [Porting to 0.17.0](porting_to_0_17_0.md).

## Part 1: what stops compiling

### In programs

Nothing.

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `EmbeddingError` has two variants more, `BuildValue { source, message }` and `Refused { source, message }`, and `Parse` is a failure of the parse alone ([expression_engine.md](../design/expression_engine.md) §6). A text that parses and whose value the build cannot compute is `BuildValue`, displayed `'<source>' could not be computed at build: <reason>`: `eval_const_expr("dataset_group_open('nope')")` over a catalog without `nope` is ``'dataset_group_open('nope')' could not be computed at build: dataset_group_open: failed to resolve 'nope': … dataset 'nope' not found`` followed by `↳ in 'out' (dataset_group_open) …` and its inputs, where it was `Parse`, displayed ``parse error in 'dataset_group_open('nope')': a value this program computes at build could not be computed: …``. A text that parses and that the compiler refuses for anything but an unknown function or a wiring type mismatch is `Refused`, displayed `'<source>' is refused: <message>`: `hash(1, 2, 3)` is ``'hash(1, 2, 3)' is refused: line 2, col 8: `hash` takes 1 argument (`input`), and got 3``, and so are a constant a node refuses (`clamp(5, 10, 1)`, `u64_div(1, 0)`), a parameter given twice or by a name the function lacks, and a value an evaluation with bound operands writes that its slot does not hold, each of which was `Parse`. The class is read from the compiler's error, not from its message. The enum is `#[non_exhaustive]`, so a match outside polydat has a wildcard arm already, which now takes these | a match whose `Parse` arm handled a missing dataset, a failed conversion or a refused call, or a test that asserted `Parse` for one | match `BuildValue` and `Refused` where `Parse` handled them, and keep `Parse` for text that does not parse |
| `iteration::comprehension::flatten::flatten_static_sources` returns `Result<Comprehension, EvalError>`: `Err(EvalError::EvalFailed { var, source, message })` for the first source, in clause order, that it evaluates and that fails, with the message the traversal reports for it, where it kept such a source as written for the traversal to fail on ([comprehension_forms.md](../design/comprehension_forms.md) §10.7.7). A computed integer range comes back as `Source::IntRange` of its bounds, where it was a `Source::Literal` of its values | a caller that used the returned `Comprehension` directly | handle the `Result`: `?`, or report the clause and message |

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A comprehension source that is an expression, whose evaluation failed, reports the expression's own error and no hint about literal lists ([comprehension_forms.md](../design/comprehension_forms.md) §3.1.1). `for p in matching_profiles('nope', '') { … }` over a catalog without `nope` is refused when the program is built, as the next row says, as ``for_each clause 'p in matching_profiles('nope', '')': 'matching_profiles('nope', '')' could not be computed at build: dataset_group_open: failed to resolve 'nope': …``, where it was ``for_each clause 'p in …': parse error in 'matching_profiles('nope', '')': for_each clause expression failed to evaluate: parse error in 'matching_profiles('nope', '')': a value this program computes at build could not be computed: …`` followed by `spec: …` and "If this was meant as a literal list (e.g. `1, 10, 100`), it should contain only literal values separated by commas. If it was meant as an expression, fix the underlying evaluation error." `evaluate_spec` returns the expression's error in its class, so the source above is `EmbeddingError::BuildValue` and an unknown function in one is `UnknownNode`, where each was `Parse`; its `source` is the expression that failed, an operand's value written in place of its placeholder (`to_i64({n})` reads `to_i64(18446744073709551615)`). `pre_evaluate_clause`'s message is `for_each clause expression failed to evaluate: <error>` and `spec: <text>`, without the hint. A bound, an argument or an element of a source whose expression fails reports that expression's error, without the `range expression: …` or `list element …` lead it had. Text that does not parse as an expression and has a comma outside every bracket and string, a list its author may have meant (`1, 2 +`), keeps the hint, as ``parse error in '1, 2 +': unexpected token `,` at line 2, col 9`` and "If this was meant as a literal list (e.g. `1, 10, 100`), it should contain only literal values separated by commas; as an expression, it does not parse." A source form's own refusal (a range with no end, a generator given the wrong arguments) is `Parse` as before | a host or a tool that matched the old clause message or `evaluate_spec`'s `Parse` | match the new messages and classes |
| A failing constant source is refused at build, where it failed at traverse ([comprehension_forms.md](../design/comprehension_forms.md) §10.7.0, §10.7.7; [for_traversal.md](../design/for_traversal.md) §4). A comprehension source that reads no name, or reads only `const`s whose values are known when the program is built, is evaluated once when the program is built, and one whose evaluation fails fails `compile` on every engine and in every provenance mode, with the message `Kernel::traverse_all` gave: `for p in to_i64(18446744073709551615) { … }` is refused by the build with ``"`for p in to_i64(18446744073709551615)` at line 2, col 1: for_each clause 'p in to_i64(18446744073709551615)': 'to_i64(18446744073709551615)' could not be computed at build: to_i64: value 18446744073709551615 exceeds i64::MAX …"``, and so are a failing range bound (`0..to_i64(18446744073709551615)`), a failing list element (`[1, to_i64(18446744073709551615)]`), a source over a dataset that is not there (`matching_profiles('nope', '')`), a computed range with a step of zero, and a generator over a known `const` (`to_i64({n})` with `const n := 18446744073709551615`). It holds for a `for` statement, a producer and a derivation of it, a `fold` source, a tile's `@for` at the top and nested (under `tile 't': projection:` and `tile 't': nested projection:`), a comprehension in a module body, and one in a `for` body (under `` `for …` at …: body failed to compile:``). `polydat check`, `explain` and `compile` refuse such a program as `run` does; a program whose source reads a dataset that is absent no longer compiles. A source the build cannot judge, a function the program defines (`g(3)`) or an expression that does not fold, is left to the traversal as before, and a source that reads a wire, an input, an extern or an earlier element is evaluated, and fails, when its traversal opens. `for p in hash(1, 2, 3)` reads ``"`for p in hash(1, 2, 3)` at line 2, col 1: for_each clause 'p in hash(1, 2, 3)': 'hash(1, 2, 3)' is refused: line 2, col 8: `hash` takes 1 argument (`input`), and got 3"``, where it was ``"… element 'p': cannot type generator `hash(1, 2, 3)`: line 2, col 1: `hash` takes 1 argument …"``. A range whose bounds are expressions (`0..(n + 0)` over no name) is evaluated by its bounds and traversed as the range of them, where the build listed every value: `for p in 0..(10000000 + 0)` built in 3.9 s and 2.1 GB and builds at once, and `0..(100000000000 + 0)` keeps its count. | a program or a test that compiled with a constant source that fails, or over a dataset that is absent, and read the failure from `traverse_all` | expect the failure from `compile`; a program that should build without its data reads the dataset's name from an `extern` |
| With `set_panic_reporting_downstream(true)`, a node's failure reaches the host once, in the panic of the pull or the error of the call it receives, whole with the node and its inputs, and polydat writes nothing to stderr for it: the panic hook no longer prints `op eval panic (detail in phase errors): <first line>` for each enriched re-raise. A resolve failure of `dataset_open` and `dataset_group_open` is an audit record at `Debug`, where it was at `Error`, which a host's sink (`audit::set_log_fn`) took as a third copy of the failure; the panic carries the same text. Without the flag the hook prints the enriched failure as before, and `polydat` the binary, whose sink echoes `Warn` and `Error`, no longer prints `Error: dataset_group_open: failed to resolve …` ahead of the failure | a host that set the flag and read the notice or the `Error` record, and a test that matched either | read the failure from the panic or the error; a host that wants the resolve in its log shows the audit channel's `Debug` records |

## Part 3: new capabilities

- **A host tells a missing value from malformed text.** An embedded
  evaluation's error says which of the two it met: `Parse` for text
  that does not parse, `BuildValue` for a text that parses and reads
  something that is not there or computes something that cannot be
  computed (a dataset not in the catalog, a value out of a type's
  range), with the node's own reason, and `Refused` for a call the
  compiler refuses ([expression_engine.md](../design/expression_engine.md)
  §6.1).

## Part 4: known issues

- **`polydat run` does not walk a top-level cursor.** Outside a `for`
  body the binary advances the coordinates, and a top-level cursor's
  ordinal input stays at its default, 0; a host drives it with
  `Cursors` over `RangeSourceFactory::for_cursor_on`.
- **Without downstream reporting, a failure polydat catches is printed
  as well as returned.** A value the build computes is computed under
  `catch_unwind`, and its failure is returned as an error
  (`EmbeddingError::BuildValue`, `KernelError::ConstantFold`), but the
  process's panic hook prints the enriched re-raise first, so a bare
  host, and `polydat run`, see it on stderr beside the error. A host
  that reports failures itself sets `set_panic_reporting_downstream`.
- **An embedded expression's positions are those of its program.** The
  text is compiled as the program `out := <text>`, so a parse error or
  a refusal names line 2 and a column seven past the text's own
  (``expected expression, got the end of the input at line 2, col 11``
  for `1 +`), and `Parse`'s `position` is `None`.
- **An unknown function is read from the compiler's message.** The DSL
  front end reports a refusal as text, so `UnknownNode` is told from
  `Refused` by the `unknown function: '<name>'` its message holds; the
  other classes are read from the error's variant.

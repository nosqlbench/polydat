---
type: guide
title: Porting to 0.12.0
timestamp: 2026-12-01
description: "The 0.12.0 release notes as a host reads them, covering every change since 0.11.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues."
tags: [release, host]
---

# Porting to 0.12.0

This guide covers porting a host from polydat 0.11 to 0.12.0. It lists
every change a host sees between 0.11.0 and 0.12.0. The changes in
0.11.0 and its patch releases are in
[Porting to 0.11.0](porting_to_0_11_0.md).

The release makes two things true that a host builds on:

- **`format_u64` formats only the radixes it documents.** A radix
  other than 2, 8, 10 and 16 is refused when the program is built, so a
  number written as the second argument for another purpose, such as a
  width, is not read as decimal
  ([nodes.md](../reference/nodes.md), Conversions).
- **A predicate's form has a name a program can read.**
  `predicate_form_at` gives the key of the form a query's predicate
  takes as a `str`, the identifier the dataset publishes for the form,
  and the constant `predicate_form_keys` gives every such key
  ([nodes.md](../reference/nodes.md), RealData; the `forms` type is
  [type_system.md](../design/type_system.md) §1.8).

## Part 1: what stops compiling

### In programs

| Change | What breaks | Fix |
|---|---|---|
| `format_u64(x, radix)` refuses a constant radix other than 2, 8, 10 and 16: `radix must be one of [2, 8, 10, 16], got 12` | a program that passed another radix, which 0.11 formatted as decimal with no diagnostic | write `10` for decimal, or leave the radix out, which is decimal. For a fixed width, `zero_pad_u64(x, width)` |

### In Rust

Nothing that compiled under 0.11 stops compiling.

## Part 2: what changes quietly

Nothing. A program or call that compiles under 0.12.0 behaves as it
did under 0.11.

## Part 3: new capabilities

- **`predicate_form_at(forms, index) -> str`**, the key of the form the
  predicate of query `index` takes, such as
  `citation_percentile.range_topic_l3.eq`. It is the same for every
  query of a form, so it labels a series, where `predicate_text_at`
  gives a different text per query. It reads the `forms` constant, so
  no facet is read per cycle, and the index wraps as `predicate_at`'s
  does:

  ```polydat
  const forms := predicate_forms("dataset:profile")
  predicate := predicate_at(forms, cycle)
  form := predicate_form_at(forms, cycle)
  ```

  A form that is not a flat conjunction of comparisons on named fields
  (it holds a disjunction, or addresses a field by index) has no key.
  A facet that holds such a form is refused, whichever form the query
  takes, with the form and the reason, the first time the node is
  evaluated: `predicate_form_at: the predicates of 'dataset:profile'
  hold a form with no key`. So a facet labels every predicate or none.
- **`predicate_form_keys(source) -> str`**, a constant: the distinct
  keys of the forms a dataset's predicates take, sorted and
  comma-joined, so every value `predicate_form_at` gives. It stands
  beside `predicate_families` and `predicate_bands`. A facet that
  holds a form with no key is refused here when the program is built,
  with the same message, so a program that labels by form declares it:

  ```polydat
  const form_keys := predicate_form_keys("dataset:profile")
  ```
- **`PredicateForms::form_key_at(ordinal)` and `form_keys()`**, the
  same answers for a host that holds the `forms` value in Rust, each a
  `Result` with the reason.

## Part 4: known issues

- **`predicate_form_at` alone refuses a facet with an unkeyed form at
  its first evaluation, not when the program is built.** A node cannot
  check the value of a wire input at construction; `predicate_family_at`
  and `predicate_band_at` refuse a facet with no strata at the same
  point. Declaring the constant `predicate_form_keys` beside it moves
  the refusal to the build.

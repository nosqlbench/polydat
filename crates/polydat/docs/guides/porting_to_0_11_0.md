---
type: guide
title: Porting to 0.11.0
timestamp: 2026-11-30
description: "The 0.11.0 release notes as a host reads them, covering every change since 0.10.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues."
tags: [release, host]
---

# Porting to 0.11.0

This guide covers porting a host from polydat 0.10 to 0.11.0. It lists
every change a host sees between 0.10.0 and 0.11.0. The changes in
0.10.0 are in [Porting to 0.10.0](porting_to_0_10_0.md).

The release makes three things true that a host builds on:

- **What a dataset publishes about its predicates and records reaches
  a host as structure, in types that say what they are.** Three port
  types, `forms`, `fragment` and `admitted_rows`, state in a program's
  manifest what a wire carries, and their values hold `vectordata`'s own
  types, which a host reads by matching, with no downcast
  ([type_system.md](../design/type_system.md) §1.8).
- **The structural pathway and the text pathway are different types.**
  A record or predicate rendered by a packaged vernacular is a `str`. A
  host never tells the two apart by inspecting a value.
- **Ground truth is what vectordata reads.** A row's live neighbors, a
  facet's coverage and the rows a predicate admits come from
  vectordata 5's readers. Polydat hands them on and decides nothing
  about a dataset itself.

## Part 1: what stops compiling

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `PortType` has three new variants: `Forms`, `Fragment` and `AdmittedRows` | a `match` over `PortType` with no wildcard arm (E0004). `PortType` is exhaustive on purpose, so that a host decides what a new type means to it | add the arms. A host that binds values to a target treats `Fragment` and `AdmittedRows` as it chooses and `Forms` as a constant it reads once; a host that only names or classifies types uses `to_keyword()` and `numeric_domain()`, which need no change |
| `Value` has a new variant, `Dataset(DatasetValue)` | a `match` over `Value` with no wildcard arm (E0004) | add the arm. `DatasetValue` (`polydat::dataset_value`) has one variant per kind of dataset value when the `vectordata` feature is on, and none without it, so the arm exists in every build and the value only where the feature is |
| The `vectordata` feature builds on vectordata 5.0, where 0.10 built on 4 | a host that also depends on vectordata 4 itself links two versions, whose types do not unify | depend on vectordata through polydat's re-exports (`polydat::dataset_value::vectordata`), or move to vectordata 5. A host that reaches datasets only through polydat's nodes changes nothing |

### In programs

Nothing that compiled under 0.10 stops compiling.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A source string that names a path that exists is that dataset on disk: `"/data/my-set:profile"`, by the dataset's directory or its `dataset.yaml`. A path that exists is a path, as in vectordata's own specs; a string that names no existing path resolves through the catalogs as before | a program whose catalog dataset has the name of a file or directory that exists relative to the working directory | none, or name the dataset so it is not also a path |
| `metadata_results` reads in both encodings a dataset publishes it in: variable-length lists, and the slab of records the dataset pipeline writes. Under 0.10 the slab was refused when it was opened | a program over a pipeline-built dataset, whose `metadata_results_at`, `metadata_results_len_at` and `metadata_results_count` now answer | none |
| A dataset that publishes `metadata_content` or `metadata_predicates` as records opens, where 0.10 refused it. The scalar accessors (`metadata_value_at`, `predicate_value_at` and their relatives) refuse such a facet by name and name the nodes that read records; the record nodes refuse a scalar facet the same way | a program over a record dataset, which gets a refusal naming the node to use where it got a reader's error | read records with the record nodes of Part 3 |

## Part 3: new capabilities

### Dataset values

`polydat::dataset_value::DatasetValue`, inside `Value::Dataset`, is
what a host matches. Each variant holds `vectordata`'s type, or one of
the two pairings polydat adds because vectordata has no type for them.

| Port type | Variant | Holds |
|---|---|---|
| `admitted_rows` | `AdmittedRows(Arc<OrdinalSet>)` | vectordata's set of the base positions a query's predicate admits: `contains`, `len`, `is_empty`, `iter`. Not read until it is asked |
| `forms` | `PredicateForms(Arc<PredicateForms>)` | `census: FormCensus` (every form with its template and count, the form of each predicate, the strata), `layout: Layout`, `predicates: RecordFacet` |
| `forms` | `RecordForms(Arc<RecordForms>)` | `layout: Layout`, `binder: Binder` over every field, `records: RecordFacet` |
| `fragment` | `Predicate(PredicateFragment)` | `forms`, `form: u32` (the index of the predicate's form in `forms.census.forms()`), `ordinal: u64` |
| `fragment` | `Record(RecordFragment)` | `forms`, `ordinal: u64` |

A host prepares once per form and binds per cycle, without parsing
text and without looking anything up by name:

```rust
use polydat::ast::Value;
use polydat::dataset_value::DatasetValue;

// At construction: the forms a fragment wire can carry, from the
// kernel, before any cycle.
let sources = kernel.dataset_sources("filter").unwrap();
let [DatasetValue::PredicateForms(forms)] = sources.constants.as_slice() else {
    panic!("one predicate facet's forms");
};
// One statement and one binder per form, kept by the form's index. A
// form the layout cannot bind is this call's error, with
// `form.count()` predicates behind it.
let binders: Vec<_> = forms
    .census
    .forms()
    .iter()
    .map(|form| form.binder(&forms.layout))
    .collect();

// Per cycle: the form's index selects what was prepared.
if let Value::Dataset(DatasetValue::Predicate(fragment)) = kernel.pull("filter") {
    let record = fragment.forms.predicates.record_shared(fragment.ordinal).unwrap();
    binders[fragment.form as usize]
        .as_ref()
        .unwrap()
        .bind_each(&record, |condition, comparands| {
            // bind `comparands` at `condition.bind_type`
        })
        .unwrap();
}
```

`polydat::dataset_value::vectordata` re-exports the vectordata types
this takes, at vectordata's own paths: the record nodes
(`formats::anode`, `formats::mnode`, `formats::pnode` and
`pnode::template`), `binding` (`Layout`, `Binder`, `PredicateBinder`,
`Condition`, `BindType`, `Nullability`), `predicate_forms`
(`FormCensus`, `PredicateForm`, `PredicateStrata`, `Access`), `records`
(`RecordFacet`, `SharedBytes`, `RecordCodec`, `codec_by_name`,
`codec_names`) and `ground_truth::OrdinalSet`. They are vectordata's
types, not copies: a breaking release of vectordata that changes one is
a breaking release of polydat. The node enums (`MValue`, `OpType`,
`Comparand`) are exhaustive on purpose, so a host's `match` stops
compiling when vectordata adds a kind.

`Kernel::dataset_sources(output)` (0.11.1) answers, on a kernel of
any engine, every source of forms an output can depend on, from the
program's wiring. Under 0.11.0 only the interpreter's
`PolydatProgram::dataset_sources` answered, which a host holding a
compiled kernel could not reach. It lists `constants`
(forms fixed when the program was built, each once), `inputs` (the
`forms` and `fragment` inputs the output can depend on) and
`computed` (nodes that make forms from something not constant, whose
forms cannot be known before a cycle). It is conservative: both
branches of a selection are followed.

An input is read on the kernel that names it, and no host walks scopes
to resolve one. A `forms` input is a constant of the enclosing scope,
copied in when the kernel was bound, so `Kernel::input_value(name)`
hands back the forms before any cycle. A `fragment` input is a
per-cycle value and holds nothing at construction. So an op with a
scope of its own, which must know the forms when it is built, declares
`extern forms: forms` and makes the fragment itself with
`predicate_at(forms, q)`; it does not take the fragment across the
boundary. [Questions a host asks](host_questions.md) runs both.

### Nodes

Every node below takes a source string or a handle, as the other
dataset nodes do.

- **Forms and fragments.** `predicate_forms(source) -> forms` and
  `predicate_at(forms, q) -> fragment`; `record_forms(source) -> forms`
  and `record_at(forms, row) -> fragment`. The forms nodes have only
  constant inputs, so a facet is surveyed when the program is built. A
  fragment node reads no record and allocates nothing.
- **The admitted rows.** `admitted_rows_at(source, q) -> admitted_rows`,
  with `admitted_rows_contain(rows, ordinal)` and
  `admitted_rows_len(rows)` to read it in a program.
- **Record fields.** A field of a metadata record at its own type, in
  two steps. `record_field_i64(source, "age")` resolves the field once,
  when the program is built: a field the records lack, one of another
  type, one whose type the layout does not establish and one the
  dataset declares may be null is a build error naming the field.
  `record_i64_at(field, row)` reads it and checks nothing per record.
  The pairs are `record_field_str`/`record_str_at`, `_bool`, `_i64`
  (16-bit and 32-bit fields widen), `_f64` (16-bit and 32-bit fields
  widen) and `_bytes`. A field of a type with no port type (decimal,
  timestamp, identifier, list, map) reaches a host through a record
  fragment.
- **Text, in a packaged vernacular.** `record_text_at(source,
  vernacular, row)`, `predicate_text_at(source, vernacular, q)` and the
  constant `record_layout_text(source, vernacular)`, each a `str`
  rendered by the vernacular vectordata packages under that name. An
  unknown name is refused with the names that exist.
- **Projections and strata**, constants: `record_field_names` and
  `predicate_field_names` (comma-joined), `predicate_families` and
  `predicate_bands`, with `predicate_family_at(source, q)` and
  `predicate_band_at(source, q)`.
- **Filtered ground truth by name.** `prefiltered_neighbor_indices_at`,
  `prefiltered_neighbor_distances_at`,
  `postfiltered_neighbor_indices_at` and
  `postfiltered_neighbor_distances_at`. `filtered_neighbor_indices_at`
  and `filtered_neighbor_distances_at` are unchanged: the prefiltered
  facet under its legacy name.
- **Live neighbors.** A query's row as vectordata defines it, without
  the padding: `neighbor_live_indices_at` (a `vec_i64` as long as the
  row's live depth) and `neighbor_live_depth_at`, with the same two
  under a `prefiltered_` or `postfiltered_` prefix. The fixed-width
  accessors stay for a consumer that needs the row as written.
- **Coverage.** vectordata's coverage of a ground-truth facet at a
  depth `k`: `neighbor_full_rows`, `neighbor_empty_rows` and
  `neighbor_recall_ceiling`, with the same three under a
  `prefiltered_` or `postfiltered_` prefix. A depth of zero or deeper
  than the facet is refused, and so is a filtered facet of a profile
  whose base window does not start at zero.

### For tests

- **`vectordata-fixtures` feature.** Re-exports the small predicated
  dataset vectordata embeds as `polydat::library::vectors::fixtures`
  (`predicated(dir)` writes it and returns the path a source string
  names; `PREDICATED_PROFILES`, `PREDICATED_DEPTH`), so a host that
  reaches vectordata only through polydat tests against the same copy.
  Off by default. The dataset is regenerated from the pipeline, so a
  test asserts properties of it and not particular rows.

## Part 4: known issues

- **Binding a predicate allocates on every call.** vectordata's
  predicate binder decodes the predicate's tree each time it binds.
  Binding a metadata record does not allocate. Polydat's fragment adds
  nothing to either: it carries an index and an ordinal.
- **A refusal at build is reported as a constant that could not be
  computed.** A record field the layout lacks, an unknown vernacular
  and a facet of the wrong shape are refused when the program is built,
  and the error is the compiler's for a constant node, with the node's
  own message inside it.
- **A dataset value has no JSON form.** `to_json_value` of a dataset
  value is its description as a string. It is structure for a host to
  bind, not data to serialize.

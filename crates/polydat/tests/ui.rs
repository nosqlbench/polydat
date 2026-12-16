// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Compile-fail tests for `#[polydat_node]`. Every diagnostic the
//! attribute can emit has a case under `tests/ui/fail/`, and the
//! expected compiler output lives beside it in a `.stderr` file. A
//! change to a message shows up as a diff here; regenerate the
//! snapshots with `TRYBUILD=overwrite cargo test --test suite ui::` and review
//! the diff. `tests/ui/pass/` holds the shapes that must keep
//! compiling.
//!
//! Each case is a separate compile, so the suite takes most of a
//! minute. It is ignored by default and run explicitly:
//!
//! ```sh
//! cargo test --test suite ui:: -- --ignored
//! ```
//!
//! CI runs it on every push.

#[test]
#[ignore = "one compile per case; run with --ignored, as CI does"]
fn node_attribute_diagnostics() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/*.rs");
    t.compile_fail("tests/ui/fail/*.rs");
}

/// The subcontext seal (`kernel/subcontext`): the two crate-private
/// entry points a caller could use to bypass the typed child
/// construction must not compile from outside the crate, nor the
/// interpreter kernel's construction and scope hooks, nor the register
/// behind a `SharedCell`. Five compiles, so this one runs by default.
#[test]
fn kernel_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/seal/*.rs");
}

/// The plan seal (engines.md §3.5): the plans an `Assigner` and an
/// `Accessor` work out for the kernel they hold are applied by hooks
/// only the crate can call, so a host cannot make a plan on one kernel
/// and apply it to another, and no path outside the crate names a plan
/// type. Three compiles, so this one runs by default.
#[test]
fn plan_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/plan_seal/*.rs");
}

/// The reference seal (engines.md §3.5): a reference to an input or an
/// output describes the kernel that resolved it and writes or reads
/// nothing by itself. No public method of a kernel takes one, a binding
/// resolves its own and takes none from outside, and only polydat's own
/// forms hold a binding's kernel, so a reference resolved on a kernel
/// of one program cannot be used on a kernel of another. A stream's
/// reference, which the `_at` writes take, is made only by a kernel, and
/// no other reference stands for one. Nine compiles, so this one runs
/// by default.
#[test]
fn reference_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/reference_seal/*.rs");
}

/// The index seal (engines.md §3.5): a position among a kernel's inputs
/// or outputs, and a compiled kernel's buffer slot, are the kernel's
/// own. No public method of a kernel takes one: the indexed reads and
/// writes are hooks only the crate can call, a host reaches positions
/// through a binding that holds the kernel (`Assigner`, `Accessor`,
/// `SlotReader`), and the interpreter's raw state, and the
/// provenance-scan state it is measured against, are crate-private. So
/// an index from a kernel of one program cannot be used on a kernel of
/// another. Seven compiles, so this one runs by default.
#[test]
fn index_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/index_seal/*.rs");
}

/// The comprehension seal (comprehension_forms.md §9.6): an evaluator
/// and the IR compiler take a validated tree, a `Validated` is built
/// only by `validate`, and an `ir::Program` only by the compiler. Each
/// way around that must not compile from outside the crate. Four
/// compiles, so this one runs by default.
#[test]
fn comprehension_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/comprehension_seal/*.rs");
}

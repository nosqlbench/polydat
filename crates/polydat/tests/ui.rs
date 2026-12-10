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
/// construction must not compile from outside the crate. Two compiles,
/// so this one runs by default.
#[test]
fn kernel_seal() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/seal/*.rs");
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

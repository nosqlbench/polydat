// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Polydat — a variates construction engine: one function graph,
//! compiled from Polydat source or built programmatically, run on the
//! interpreter, as closures, or as native code, with the same values
//! on every engine.
//!
//! This crate is the facade over three crates and re-exports each at
//! the paths it always had: [`polydat_grammar`] (the language),
//! [`polydat_core`] (the runtime), and [`polydat_nodes`] (the node
//! library, under [`library`] beside the nodes the core keeps). A
//! program that compiles against `polydat` sees one crate.
//!
//! # Quick start
//!
//! ## From DSL source
//!
//! The simplest way to build a kernel is from Polydat DSL source, on the
//! default engine (native code with the `jit` feature, closures without):
//!
//! ```rust
//! use polydat::dsl::{CompileOptions, compile};
//!
//! let mut kernel = compile(
//!     r#"
//!     input cycle: u64
//!     hashed := hash(cycle)
//!     user_id := mod(hashed, 1000000)
//! "#,
//!     &CompileOptions::default(),
//! )
//! .unwrap();
//!
//! kernel.put_coordinates(&[42]);
//! let user_id = kernel.pull("user_id").as_u64();
//! assert!(user_id < 1_000_000);
//! ```
//!
//! ## From the assembler API
//!
//! For programmatic construction:
//!
//! ```rust
//! use polydat::Kernel;
//! use polydat::compile::assembly::{PolydatAssembler, WireRef};
//! use polydat::library::hash::Hash;
//! use polydat::library::arithmetic::Mod;
//!
//! let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
//! asm.add_node("hashed", Box::new(Hash::new()), vec![WireRef::input("cycle")]);
//! asm.add_node("user_id", Box::new(Mod::new(1_000_000)), vec![WireRef::node("hashed")]);
//! asm.add_output("user_id", WireRef::node("user_id"));
//!
//! let mut kernel = asm.compile_interpreter().unwrap();
//! kernel.put_coordinates(&[42]);
//! assert!(kernel.pull_ref("user_id").as_u64() < 1_000_000);
//! ```
//!
//! (The crate runs no doctests; both examples are
//! `tests/rustdoc_examples.rs`.)
//!
//! # Documentation
//!
//! The rustdoc covers the API. The narrative documentation is the
//! `docs/` directory of this crate's package, so it is on disk beside
//! this source wherever the crate is, and in the repository under
//! `crates/polydat/docs/`, organized by the
//! [documentation index](https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/README.md).
//!
//! The grammar, the scope model and the node library are how a host
//! shapes data and carries it between scopes. Before concluding polydat
//! cannot do something, look it up:
//!
//! - [Questions a host asks](https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/guides/host_questions.md)
//!   (`docs/guides/host_questions.md`): how a constant and how a
//!   per-cycle value reach a child scope, and what a kernel knows before
//!   its first cycle, each answered by running two programs.
//! - [The grammar](https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/design/polydat_grammar.md)
//!   (`docs/design/polydat_grammar.md`) and
//!   [the node reference](https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/reference/nodes.md)
//!   (`docs/reference/nodes.md`).
//! - `AGENTS.md`, beside `docs/`, routes a question to the document that
//!   answers it and says what a request for a new capability contains.

#![warn(missing_docs)]

pub use polydat_core::{
    Const, Engine, EnginePlan, EngineRegions, HeldSlotKernel, JitMode, Kernel, KernelError,
    KernelProgram, NotNative, ProgramId, Provenance, Region, RegionKind, RegionNode,
    ResourceAccessor, ResourceScope, ScopeJoinError, SlotKernel, SlotReader, WriteError, ast,
    audit, binder, compile, convert, dataset_value, derive_support, dsl, half, inventory,
    iteration, kernel, numeric, polydat_node, resource, set_panic_reporting_downstream, tile, viz,
};

/// Register a node module's signatures and builder with the runtime
/// ([`dsl::registry::NodeRegistration`]): the core's macro, which a host
/// that depends on `polydat` alone calls as `polydat::register_nodes!`.
/// It names `inventory` through the crate it is exported from, so the
/// host needs no `inventory` dependency of its own.
pub use polydat_core::register_nodes;

/// The node library: the nodes the compiler keeps
/// (`polydat_core::library`) and the node library (`polydat_nodes`),
/// side by side at the paths they always had.
pub mod library {
    pub use polydat_core::library::*;
    pub use polydat_nodes::*;
}

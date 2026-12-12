// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The hand-written-impl invariant (library_catalog.md, "Carve-outs
//! from the canonical path") — CI gate.
//!
//! Asserts that **hand-written `impl PolydatNode for X` blocks**
//! only appear in the explicit by-design carve-out files. Every
//! workload-callable library node must route through
//! `#[polydat_node]`. The carve-out covers compiler-synthesised
//! infrastructure (programmatic-API only, fold-pass synthesised,
//! cursor-compiler synthesised) and Rust-internal composition
//! primitives that have no DSL surface.
//!
//! Adding a hand-written `impl PolydatNode for X` to any other
//! `polydat-core/src/library/**` or `polydat-nodes/src/**` file fails this test. The escape
//! hatch is to either (a) migrate to `#[polydat_node]`, or (b)
//! add an entry to `CARVEOUT_FILES` below with a doc-style
//! comment justifying the architectural exception.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Files allowed to contain hand-written `impl PolydatNode for`
/// blocks. Each entry must have a justifying rationale recorded
/// at the top of the file's module doc (see e.g.
/// `identity.rs`'s module comment for the canonical pattern).
const CARVEOUT_FILES: &[&str] = &[
    // Compiler-synthesised infrastructure: PortPassthrough
    // (extern-port nodes), ConstHandle / ConstExt (fold-pass
    // synthesised from runtime Handle/Ext values).
    "../polydat-core/src/library/identity.rs",
    // Compiler-synthesised: AssertType / AssertValue (assembled
    // by `assert_type_node` / `assert_value_node`, runtime
    // PortType / ConstConstraint dispatched).
    "../polydat-core/src/library/assertions.rs",
    // Rust-internal composition primitive: LutSample backs the
    // `dist_*` family; no DSL surface (the `dist_*` functions
    // are the workload-callable wrappers).
    "../polydat-nodes/src/sampling/lut.rs",
    // Compiler-synthesised: LateNode, the stand-in the compiler builds
    // over any node whose state constant is fixed only at
    // initialization, forwarding to the node its memo built.
    "../polydat-core/src/library/late.rs",
    // Compiler-synthesised: FoldNode, the node a `fold` lowers to, whose
    // outputs are the accumulator's members and whose inputs only the
    // lowering knows.
    "../polydat-core/src/library/fold.rs",
];

#[test]
fn no_handwritten_polydat_node_impl_outside_carveouts() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // The nodes the compiler keeps, and the node library.
    let roots = [
        crate_root.join("../polydat-core/src/library"),
        crate_root.join("../polydat-nodes/src"),
    ];
    for root in &roots {
        assert!(root.exists(), "expected {} to exist", root.display());
    }

    let mut offending: Vec<String> = Vec::new();
    let carveout: HashSet<PathBuf> = CARVEOUT_FILES
        .iter()
        .map(|p| crate_root.join(p).components().collect())
        .collect();

    let mut check = |path: &Path| {
        if carveout.contains(path) {
            return;
        }
        let body = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(_) => return,
        };
        for (lineno, line) in body.lines().enumerate() {
            // Lines inside a `macro_rules!` body are read too, so a
            // macro that writes `impl PolydatNode for $name` fails
            // the same way a literal impl does.
            let line = line.trim_start();
            if line.starts_with("impl PolydatNode for")
                || line.starts_with("impl<") && line.contains("PolydatNode for")
            {
                let rel = path.strip_prefix(crate_root).unwrap_or(path);
                offending.push(format!(
                    "{}:{}: hand-written `impl PolydatNode for`",
                    rel.display(),
                    lineno + 1,
                ));
            }
        }
    };
    for root in &roots {
        visit_rust_files(root, &mut check);
    }

    assert!(
        offending.is_empty(),
        "Hand-written-impl invariant violated — hand-written `impl PolydatNode for X` \
         blocks must use the `#[polydat_node]` macro, OR the file must be \
         added to CARVEOUT_FILES in `polydat/tests/hand_written_impl_invariant.rs` with \
         a justifying rationale.\n\nOffending sites:\n  {}\n",
        offending.join("\n  ")
    );
}

fn visit_rust_files(dir: &Path, visit: &mut dyn FnMut(&Path)) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            visit_rust_files(&path, visit);
        } else if path.extension().is_some_and(|e| e == "rs") {
            visit(&path);
        }
    }
}

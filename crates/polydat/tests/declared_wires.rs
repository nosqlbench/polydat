// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `transform::declared_wires` answers the same question the compiler
//! does, from the source instead of from a compiled program.
//!
//! `run --emit` needs the names of a scope's wires before the program
//! is compiled, because the emit binding it appends names them. Reading
//! them from the source spares the run a probe compile, so it pays for
//! one compile and reports that one as its compile time.
//!
//! A second reading of "what does this scope bind" is only safe if it
//! agrees with the first. This checks that it does, over the example
//! programs and the shapes the binary's own tests use.

use polydat::dsl::compile::{CompileOptions, compile, compile_interpreter};
use polydat::dsl::parse_polydat;
use polydat::dsl::transform::declared_wires;
use polydat::{Engine, JitMode, Kernel, Provenance};

/// A scope's outputs keep the source's order (the coordinate's
/// passthrough aside), a `shared` cell's and a `shared` record's members
/// where their binding stands, on every engine, and the source's reading names them in the same order: the
/// order `run --emit` writes them in.
#[test]
fn shared_cells_keep_the_source_order_of_outputs() {
    let src = "input cycle: u64\n\
               point(x: f64, y: f64) -> (x: f64, y: f64) := {\n    x := x\n    y := y\n}\n\
               t := cycle as f64\n\
               shared home := point(1.0, 2.0)\n\
               a := t + 1.0\n\
               shared n := 0\n\
               home_y := home.y\n";
    let want = ["t", "home.x", "home.y", "a", "n", "home_y"];
    let declared = declared_wires(&parse_polydat(src).expect("it parses"));
    assert_eq!(declared.root.names, want, "the source's reading");
    let mut engines = vec![Engine::Interpreter(JitMode::Off)];
    for mode in [Provenance::Raw, Provenance::PushPull] {
        engines.push(Engine::Closures(mode));
        engines.push(Engine::Native(mode));
        if cfg!(feature = "jit") {
            engines.push(Engine::PureNative(mode));
        }
    }
    for engine in engines {
        let kernel = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let names: Vec<String> = Kernel::output_names(kernel.as_ref())
            .into_iter()
            .filter(|n| !n.starts_with("__") && n != "cycle")
            .collect();
        assert_eq!(names, want, "{engine}");
    }
}

/// The compiler's answer for the root scope: the outputs a program
/// declares, less the inputs it declares and the compiler's own, whose
/// names carry `__` (an adapter, the record a member is read from,
/// `m__anon_0.mean`).
fn compiled_root_names(src: &str) -> Vec<String> {
    let kernel = compile_interpreter(src, &CompileOptions::default()).expect("it compiles");
    let program = kernel.program();
    let inputs = program.input_names();
    program
        .own_output_names()
        .into_iter()
        .filter(|n| !n.contains("__") && !inputs.iter().any(|i| i == n))
        .map(str::to_string)
        .collect()
}

fn check(label: &str, src: &str) {
    let declared = declared_wires(&parse_polydat(src).expect("it parses"));
    assert_eq!(
        declared.root.names,
        compiled_root_names(src),
        "{label}: the source's reading and the compiler's disagree"
    );
}

#[test]
fn the_root_scope_reads_the_same_from_source_as_from_the_compiler() {
    check(
        "scalar chain",
        "input cycle: u64\nh := hash(cycle)\nn := mod(h, 100)\n",
    );
    check(
        "const and volatile",
        "input cycle: u64\nconst k := 7\nvolatile v := hash(cycle)\nout := u64_add(v, k)\n",
    );
    check(
        "tuple destructuring",
        "input cycle: u64\n(a, b) := mixed_radix(cycle, 10, 0)\n",
    );
    check(
        "a tile",
        "input cycle: u64\nn := hash(cycle)\ntile row : csv := <<<${n}>>>\n",
    );
    check(
        "a producer binding",
        "input cycle: u64\nsweep := for k in 1..4\nn := hash(cycle)\n",
    );
    // A record a standard-library module answers, called directly and
    // as a fold's start, is its members, as a node's is. Before the fix
    // the source's reading listed `w` and `k` whole, which `--emit`
    // then refused to write.
    check(
        "records of library modules",
        "input cycle: u64\nw := welford_init()\n\
         k := fold(for i in 0..3, kahan_step, kahan(0.0, 0.0), map: to_f64(_))\n\
         p := stability([1.0, 1.0], 0.1, 2)\n",
    );
}

/// A record binding binds its members, whichever module answers the
/// record: one of the program's own, or one of the standard library's,
/// which the compile resolves only where it meets it, directly, as a
/// `fold`'s starting accumulator, as an `if`'s branch, or under a
/// member read.
#[test]
fn a_record_binding_reads_its_members_from_a_library_module() {
    check(
        "a module of the program's own",
        "input cycle: u64\npair(a: u64, b: u64) -> (a: u64, b: u64) := {\n    a := a\n    b := b\n}\n\
         p := pair(cycle, 2)\n",
    );
    check(
        "a standard library module",
        "input cycle: u64\nw := welford_init()\n",
    );
    check(
        "a member of a standard library module's record",
        "input cycle: u64\nm := welford_init().mean\n",
    );
    check(
        "a standard library module over another's record",
        "input cycle: u64\nw := welford_step(welford_init(), 2.0)\n",
    );
    check(
        "a fold from a standard library accumulator",
        "input cycle: u64\nw := fold(for i in 0..4, welford_step, welford_init(), map: to_f64(_))\n",
    );
    check(
        "an if over standard library records",
        "input cycle: u64\nw := if(cycle > 1, welford_init(), welford(1, 2.0, 0.0))\n",
    );
    let declared = declared_wires(
        &parse_polydat("input cycle: u64\nw := welford_init()\n").expect("it parses"),
    );
    assert_eq!(declared.root.names, ["w.n", "w.mean", "w.m2"]);
}

/// A traversal body's wires include the element names its source
/// binds, which are not bindings of the body and appear nowhere in it
/// — they come from the comprehension, or from the producer a bare
/// name or a derivation refers to.
#[test]
fn a_traversal_body_reads_its_element_names() {
    let src = "input cycle: u64\n\
               for phase in load,verify, k in 1..4 {\n\
               \x20   n := hash(k)\n\
               }\n";
    let declared = declared_wires(&parse_polydat(src).expect("it parses"));
    let body = &declared.traversal_bodies[0];
    assert!(body.binds("phase"), "{:?}", body.names);
    assert!(body.binds("k"), "{:?}", body.names);
    assert!(body.binds("n"), "{:?}", body.names);

    let via_producer = "input cycle: u64\n\
                        sweep := for phase in load,verify, k in 1..4\n\
                        for sweep {\n\
                        \x20   n := hash(k)\n\
                        }\n";
    let declared = declared_wires(&parse_polydat(via_producer).expect("it parses"));
    let body = &declared.traversal_bodies[0];
    assert!(body.binds("phase"), "{:?}", body.names);
    assert!(body.binds("k"), "{:?}", body.names);

    let via_derivation = "input cycle: u64\n\
                          sweep := for phase in load,verify, k in 1..4\n\
                          some := for sweep where {k} > 2\n\
                          for some {\n\
                          \x20   n := hash(k)\n\
                          }\n";
    let declared = declared_wires(&parse_polydat(via_derivation).expect("it parses"));
    let body = &declared.traversal_bodies[0];
    assert!(body.binds("phase"), "{:?}", body.names);
    assert!(body.binds("k"), "{:?}", body.names);
}

/// The example programs the repository ships, which are the largest
/// real ones available: each compiles, its root scope reads the same
/// from the source as from the compiler, and every traversal body's
/// wires must cover what the compiler resolves for it.
#[test]
fn the_shipped_examples_agree() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut checked = 0;
    for entry in std::fs::read_dir(&root).expect("examples/ exists") {
        let path = entry.expect("a directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("polydat") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("readable");
        let file = parse_polydat(&src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let declared = declared_wires(&file);
        let kernel = compile_interpreter(&src, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let program = kernel.program();
        // The root scope too: the names `run --emit` selects by default.
        // A `const` captured at initialization has an input of its name,
        // the fallback a binder fills, and is a binding all the same.
        let inputs = program.input_names();
        // The names are compared in order: the compiler lists a scope's
        // outputs in the source's order, a `shared` record's cells
        // among them, which is the order `run` emits.
        let root: Vec<&str> = program
            .own_output_names()
            .into_iter()
            .filter(|n| {
                !n.contains("__")
                    && (!inputs.iter().any(|i| i == n)
                        || polydat::kernel::Kernel::output_modifier(&kernel, n)
                            .is_some_and(|m| m.is_const()))
            })
            .collect();
        let source: Vec<&str> = declared.root.names.iter().map(String::as_str).collect();
        assert_eq!(
            source,
            root,
            "{}: the source's reading of the root scope and the compiler's disagree",
            path.display()
        );
        for (i, t) in program.traversals().iter().enumerate() {
            let body = &declared.traversal_bodies[i];
            for name in t.program.own_output_names() {
                // `__`-carrying names are the compiler's own — a
                // cursor's `rows__ordinal`, an adapter, the emit
                // binding. A program never writes one and an operator
                // never names one.
                if name.contains("__") {
                    continue;
                }
                assert!(
                    body.binds(name),
                    "{}: traversal {i} binds {name}, which the source's reading missed: {:?}",
                    path.display(),
                    body.names
                );
            }
        }
        checked += 1;
    }
    assert!(checked > 0, "no example programs were checked");
}

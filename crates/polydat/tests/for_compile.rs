// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Element typing and body compilation (for_traversal.md §3.3, §4). Each `for`
//! body compiles once into a child program keyed by its lexical
//! position, with element names typed from the comprehension and outer
//! wires cascaded from the parent.

use polydat::ast::PortType;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile_interpreter;
use polydat::kernel::Kernel as _;
use polydat::kernel::{InputKind, PolydatProgram};

fn compile(src: &str) -> polydat::kernel::PolydatKernel {
    compile_interpreter(src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"))
}

fn elements(p: &PolydatProgram, idx: usize) -> Vec<(String, PortType)> {
    p.traversals()[idx].elements.clone()
}

#[test]
fn element_types_follow_the_source_table() {
    let k = compile(
        "input cycle: u64\n\
         for a in 1..4, b in 10,20,30, c in 1.5,2.5, d in load,verify, e in true,false, p in partitions(\"*/2\", 100) {\n\
             x := hash(a)\n\
         }\n",
    );
    assert_eq!(
        elements(k.program(), 0),
        vec![
            ("a".to_string(), PortType::U64),
            ("b".to_string(), PortType::U64),
            ("c".to_string(), PortType::F64),
            ("d".to_string(), PortType::Str),
            ("e".to_string(), PortType::Bool),
            ("p".to_string(), PortType::Ext),
        ]
    );
}

#[test]
fn int_among_floats_widens_and_mixed_types_are_an_error() {
    let k = compile("input cycle: u64\nfor m in 1,2.5,3 {\n    x := m\n}\n");
    assert_eq!(elements(k.program(), 0)[0].1, PortType::F64);
    let err = compile_interpreter(
        "input cycle: u64\nfor m in 1,load {\n    x := m\n}\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("mixes"), "{err}");
}

#[test]
fn generator_call_sources_take_the_node_return_type() {
    let k = compile("input cycle: u64\nfor g in hash_range(cycle, 10) {\n    x := g\n}\n");
    assert_eq!(elements(k.program(), 0)[0].1, PortType::U64);
}

#[test]
fn body_is_a_child_program_with_iteration_externs() {
    let k = compile(
        "input cycle: u64\nfor k in 1..4, limit in 10,20,30 {\n    f := hash(k)\n    g := u64_add(limit, k)\n}\n",
    );
    let parent = k.program();
    assert_eq!(parent.traversals().len(), 1);
    let t = &parent.traversals()[0];
    assert_eq!(t.span.line, 2);
    let child = &t.program;
    // Elements are typed externs of iteration kind; `cycle` is the coordinate.
    for name in ["k", "limit"] {
        let idx = child
            .find_input(name)
            .unwrap_or_else(|| panic!("child lacks {name}"));
        assert_eq!(child.input_kind(idx), Some(InputKind::IterationExtern));
        assert_eq!(child.input_port_type(name), Some(PortType::U64));
    }
    assert_eq!(child.coord_count(), 1);
    assert_eq!(child.input_name_by_idx(0), Some("cycle"));
    assert!(child.output_names().contains(&"f"));
    assert!(child.output_names().contains(&"g"));
    // The parent compiled without the body's wires.
    assert!(!parent.output_names().contains(&"f"));
}

#[test]
fn outer_wires_cascade_with_the_parents_types() {
    let k = compile(
        "input cycle: u64\nextern scale: f64 = 2.0\nbase := hash(cycle)\nlabel := \"run\"\n\
         for k in 1..4 {\n    f := u64_add(base, k)\n    s := \"{label}-{k}\"\n    z := f64_mul(scale, 1.5)\n}\n",
    );
    let t = &k.program().traversals()[0];
    let mut cascade = t.cascade.clone();
    cascade.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        cascade,
        vec![
            ("base".to_string(), PortType::U64),
            ("label".to_string(), PortType::Str),
            ("scale".to_string(), PortType::F64),
        ]
    );
    for (name, ty) in &cascade {
        assert_eq!(t.program.input_port_type(name), Some(*ty));
    }
}

#[test]
fn traversal_over_a_producer_resolves_its_comprehension() {
    let k = compile(
        "input cycle: u64\nsweep := for k in 1..4, limit in 10,20,30 order halton/5\nfor sweep {\n    f := hash(k)\n    g := u64_add(limit, k)\n}\n",
    );
    let p = k.program();
    assert_eq!(p.producers().len(), 1);
    assert_eq!(p.producers()[0].name, "sweep");
    assert_eq!(
        elements(p, 0),
        vec![
            ("k".to_string(), PortType::U64),
            ("limit".to_string(), PortType::U64)
        ]
    );
    let err = compile_interpreter(
        "input cycle: u64\nfor nowhere {\n    f := hash(cycle)\n}\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("no producer named 'nowhere'"),
        "{err}"
    );
}

#[test]
fn nested_bodies_compile_to_nested_programs_once_each() {
    let k = compile(
        "input cycle: u64\nfor p in partitions(\"*/4\", 1000) {\n    outer := cardinality(p)\n\
         for t in 0..20 {\n        mid := u64_add(outer, t)\n        for d in 0..50 {\n            leaf := u64_add(mid, d)\n        }\n    }\n}\n",
    );
    let top = k.program();
    assert_eq!(top.traversals().len(), 1);
    let level1 = &top.traversals()[0].program;
    assert_eq!(level1.traversals().len(), 1);
    let level2 = &level1.traversals()[0].program;
    assert_eq!(level2.traversals().len(), 1);
    let level3 = &level2.traversals()[0].program;
    assert!(level3.traversals().is_empty());
    // Cascade reaches through levels: `mid` from level 2, `outer` from level 1.
    assert_eq!(
        level2.traversals()[0].cascade,
        vec![("mid".to_string(), PortType::U64)]
    );
    assert_eq!(
        level1.traversals()[0].cascade,
        vec![("outer".to_string(), PortType::U64)]
    );
    // Three programs exist however many tuples the traversal would dispense.
    assert!(level3.output_names().contains(&"leaf"));
}

#[test]
fn body_type_errors_are_reported_at_compile_time() {
    let err = compile_interpreter(
        "input cycle: u64\nfor name in load,verify {\n    x := u64_add(name, 1)\n}\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("for name in load, verify"),
        "{err}"
    );
    assert!(err.to_string().contains("body failed to compile"), "{err}");
}

#[test]
fn unknown_outer_name_is_an_error_in_the_body() {
    let err = compile_interpreter(
        "input cycle: u64\nfor k in 1..4 {\n    x := hash(missing)\n}\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("missing"), "{err}");
}

#[test]
fn body_may_not_declare_another_coordinate() {
    let err = compile_interpreter(
        "input cycle: u64\nfor k in 1..4 {\n    input other: u64\n    x := hash(other)\n}\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("cannot declare input 'other'"),
        "{err}"
    );
}

#[test]
fn a_body_with_a_cursor_over_an_element_compiles() {
    let k = compile(
        "input cycle: u64\nfor p in partitions(\"*/4\", 1000) {\n    cursor rows = range(0, 1000) over p\n    row := mod_in(cycle, rows.cursor)\n}\n",
    );
    let child = &k.program().traversals()[0].program;
    assert_eq!(child.cursor_schemas().len(), 1);
    assert!(child.output_names().contains(&"row"));
}

/// Validation is a stage of the compile (comprehension_forms.md §5):
/// a comprehension that violates a V-axiom is refused at the statement
/// that names it, with the axiom's error. Here V4: `shells` walks a
/// lattice, and a union is not one.
#[test]
fn a_comprehension_that_violates_a_v_axiom_is_a_compile_error() {
    let err = compile_interpreter("input cycle: u64\nbase := for [ for k in 1..3, for k in 5..7 ]\ncorner := for base order shells\n", &CompileOptions::default())
    .unwrap_err();
    assert!(err.to_string().contains("V4"), "{err}");
    assert!(err.to_string().contains("line 3"), "{err}");
}

/// A derivation's `where` joins a base's `where` as one filter, so a
/// chain of filtering derivations is ordered like one filtered `for`.
#[test]
fn a_chain_of_filtering_derivations_is_one_filter() {
    compile_interpreter("input cycle: u64\nbase := for k in 1..10\nlow := for base where {k} < 8\ncorner := for low where {k} > 2 order extrema/1\n", &CompileOptions::default())
    .expect("one filter under the order");
}

/// A degenerate composition (comprehension_forms.md §5.8) compiles
/// under a lax compile with a `ComprehensionWarning` in the event log,
/// and a strict compile refuses it with the warning as the error.
#[test]
fn a_degenerate_composition_warns_lax_and_fails_strict() {
    use polydat::dsl::compile::{CompileOptions, compile_interpreter, compile_interpreter_logged};
    use polydat::dsl::events::{CompileEvent, CompileEventLog};
    // `extrema` over a one-axis input collapses to its ends.
    let src = "input cycle: u64\nends := for k in 1..10 order extrema/1\n";
    let mut log = CompileEventLog::new();
    compile_interpreter_logged(src, &CompileOptions::default(), &mut log).unwrap();
    let warned = log.events().iter().any(|e| {
        matches!(e, CompileEvent::ComprehensionWarning { line, warning, .. }
            if *line == 2 && warning.contains("one-axis"))
    });
    assert!(warned, "{:?}", log.events());
    let strict = CompileOptions::default().strict(true);
    let err = compile_interpreter(src, &strict).unwrap_err();
    assert!(err.to_string().contains("strict mode"), "{err}");
    assert!(err.to_string().contains("line 2"), "{err}");
}

/// `over` naming a wire that is not a spec string or partition-typed
/// is a compile error (for_traversal.md §7), not the first
/// activation's.
#[test]
fn over_naming_a_non_partition_wire_is_a_compile_error() {
    let err = compile_interpreter("input cycle: u64\nfor k in 1..3 {\n    cursor rows = range(0, 100) over k\n    v := rows.ordinal\n}\n", &CompileOptions::default())
    .unwrap_err();
    assert!(err.to_string().contains("`over` names a u64 wire"), "{err}");
    let err = compile_interpreter(
        "input cycle: u64\ncursor rows = range(0, 100) over 42\nv := rows.ordinal\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("`over` names a u64 wire"), "{err}");
}

/// A cursor's `partitions` projection as a `for` source
/// (for_traversal.md §3.3): the element is `ext`, the wire the source
/// reads is an output of the program that declares the cursor, and a
/// program that does not read the projection has no such wire.
#[test]
fn a_for_over_a_cursors_partitions_reads_a_wire_the_parent_keeps() {
    let cursor = "input cycle: u64\ncursor rows = range(0, 10) over \"*/4\"\n";
    let k = compile(&format!(
        "{cursor}for p in rows.partitions {{\n    cursor part = range(0, 10) over p\n    row := part.ordinal\n}}\n"
    ));
    assert_eq!(
        elements(k.program(), 0),
        vec![("p".to_string(), PortType::Ext)]
    );
    assert_eq!(
        k.program().output_port_type("rows__partitions"),
        Some(PortType::Ext)
    );
    // The program compiles, so V3 found the source's name bound by the
    // scope: a name nothing binds is refused.

    let unread = compile(&format!("{cursor}z := rows.ordinal\n"));
    assert_eq!(unread.program().output_port_type("rows__partitions"), None);
    let plain = compile(&format!(
        "{cursor}z := rows.ordinal\nn := partition_count(rows.partitions)\n"
    ));
    assert!(plain.program().node_count() > unread.program().node_count());
}

/// A body that declares a cursor of the name its `for` source projects
/// reads its own cursor inside: the parent's wire is read when the
/// traversal opens and is not cascaded over the body's.
#[test]
fn a_body_cursor_of_the_same_name_is_not_shadowed_by_the_cascade() {
    let k = compile(
        "input cycle: u64\ncursor rows = range(0, 10) over \"*/4\"\nfor p in rows.partitions {\n    cursor rows = range(0, 10) over p\n    n := partition_count(rows.partitions)\n}\n",
    );
    let t = &k.program().traversals()[0];
    assert!(t.cascade.is_empty(), "{:?}", t.cascade);
    assert_eq!(t.program.cursor_schemas().len(), 1);
}

/// A projection the scope has no wire for is refused when the program
/// is compiled, at the statement that reads it, and is not a V3 warning
/// (for_traversal.md §3.3).
#[test]
fn a_projection_with_no_wire_is_a_compile_error() {
    for (src, want) in [
        (
            "input cycle: u64\nfor p in rows.partitions {\n    z := p\n}\n",
            "`for p in rows.partitions` at line 2, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        // A nested source is refused in the body it is written in.
        (
            "input cycle: u64\nfor k in 1,2 {\n    for p in rows.partitions {\n        z := p\n    }\n}\n",
            "source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "input cycle: u64\nfor k in 1,2 {\n    n := partition_count(rows.partitions)\n}\n",
            "`rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "input cycle: u64\ncursor rows = until_elapsed(10, 5)\nn := partition_count(rows.partitions)\n",
            "cursor `rows` is an extending cursor, whose extent grows as it runs, so it has no partition list",
        ),
    ] {
        let err = compile_interpreter(src, &CompileOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains(want), "{src}\n{err}");
        assert!(!err.contains("rows__partitions"), "{err}");
    }
}

/// A producer over a cursor's `partitions` reads the projection's wire
/// as a name of its scope: a traversal over it opens, and a stream,
/// which has no scope, refuses it naming that wire.
#[test]
fn a_producer_over_a_cursors_partitions_traverses_and_is_refused_as_a_stream() {
    let mut k = compile(
        "input cycle: u64\ncursor rows = range(0, 10) over \"*/4\"\nsweep := for p in rows.partitions, k in 1,2\nfor sweep {\n    z := u64_add(start_of(p), k)\n}\n",
    );
    k.put_coordinates(&[0]);
    let stream = k.traverse(0).unwrap();
    assert_eq!(stream.len(), 8);
    let mut last = stream.activation(7).unwrap();
    assert_eq!(last.cycle(0).pull("z").as_u64(), 10);

    let v = k.pull_ref("sweep").clone();
    let refused = match v.as_streamer().unwrap().coordinate_stream() {
        Ok(_) => panic!("a stream has no scope to read the projection from"),
        Err(e) => e.to_string(),
    };
    assert!(
        refused.contains("clause 'p' needs a scope to bind rows__partitions"),
        "{refused}"
    );
}

/// A module's scope has no cursor, so a producer in a module body that
/// reads a projection is refused where the module is called.
#[test]
fn a_module_producer_over_a_projection_is_refused() {
    let err = compile_interpreter(
        "input cycle: u64
sweep(n: u64) -> (out: u64) := {
    parts := for p in rows.partitions
    out := n
}
z := sweep(cycle)
",
        &CompileOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`"),
        "{err}"
    );
}

/// The `partitions` wire carries the list a host resolves for the same
/// cursor with `cursor_over_partitions_on` (cursor_partitions.md §7.2):
/// over a literal clause and extent, over a clause and an extent the
/// program computes, and under a cursor limit, which clamps the extent
/// both resolve against.
#[test]
fn the_partitions_wire_is_the_list_a_host_resolves() {
    use polydat::Kernel;
    use polydat::dsl::compile::{CompileOptions, compile_interpreter};
    use polydat::iteration::cursor_partition::cursor_over_partitions_on;
    let literal =
        "input cycle: u64\ncursor rows = range(0, 100) over \"20%,30%,*\"\nz := rows.partitions\n";
    let computed = "input cycle: u64\nextern total: u64 = 100\nextern spec: str = \"20%,30%,*\"\ncursor rows = range(10, total) over spec\nz := rows.partitions\n";
    for (src, limit, bounds) in [
        (literal, None, vec![(0, 20), (20, 50), (50, 100)]),
        (computed, None, vec![(0, 18), (18, 45), (45, 90)]),
        (literal, Some(10), vec![(0, 2), (2, 5), (5, 10)]),
        (computed, Some(10), vec![(0, 2), (2, 5), (5, 10)]),
    ] {
        let mut options = CompileOptions::default();
        options.cursor_limit = limit;
        let mut k = compile_interpreter(src, &options).unwrap_or_else(|e| panic!("{src}: {e}"));
        k.put_coordinates(&[0]);
        let schema = k.cursor_schemas()[0].clone();
        let host = cursor_over_partitions_on(&mut k, &schema).unwrap();
        let wire = k.pull("z");
        let list = wire.as_partition_list().expect("a partition list");
        assert_eq!(list.as_slice(), host.as_slice(), "{src} limit {limit:?}");
        let got: Vec<(u64, u64)> = host.iter().map(|p| (p.start_ord, p.end_ord)).collect();
        assert_eq!(got, bounds, "{src} limit {limit:?}");
    }
}

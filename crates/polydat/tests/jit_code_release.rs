// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Native code is mapped exactly as long as something can call it.
//!
//! A kernel's native code lives in executable pages that the kernel,
//! its forks, and the cones of an interpreter program share. The pages
//! are released when the last of those is dropped, so a process that
//! builds kernels for as long as it runs holds the code of the kernels
//! it still has and no more. The test counts the executable regions of
//! the process (`/proc/self/maps`) around building and dropping
//! kernels on each engine that runs native code, and, for programs of
//! every kind (tiles and their projection bodies, refused builds, fold
//! bodies, stream carries, late constants, children of a module), the
//! process's regions of every kind around building and dropping them
//! on every engine.
//!
//! The count is a property of the whole process, so this file is a
//! test binary of its own with one test: nothing else maps or unmaps
//! code while it measures.

#![cfg(all(feature = "jit", target_os = "linux"))]

use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The number of executable regions mapped into this process.
fn executable_regions() -> usize {
    std::fs::read_to_string("/proc/self/maps")
        .expect("/proc/self/maps is readable")
        .lines()
        .filter(|line| {
            line.split_whitespace()
                .nth(1)
                .is_some_and(|perms| perms.contains('x'))
        })
        .count()
}

/// A program whose every node lowers to native code, with a constant
/// that differs per build so no two builds are the same program.
fn program(n: u64) -> String {
    format!(
        "input cycle: u64\n\
         h := hash(cycle)\n\
         m := mod(h, {})\n\
         f := unit_interval(h)\n\
         c := clamp_f64(f, 0.25, 0.75)\n\
         s := add(m, {n})\n",
        1000 + n
    )
}

/// Builds one kernel of [`program`] and runs a cycle on it.
fn build(engine: Engine, n: u64) -> Box<dyn Kernel> {
    let mut k = compile(&program(n), &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    k.put_coordinates(&[7]);
    let _ = k.pull("s");
    let _ = k.pull("c");
    k
}

/// One test, so that the phases run one after another in one process
/// under any runner.
#[test]
fn native_code_is_unmapped_when_its_last_holder_is_dropped() {
    kernels_and_forks_release_their_code();
    a_scope_module_keeps_its_programs_code_until_it_is_dropped();
    every_kind_of_program_returns_the_mappings_it_made();
}

/// The number of regions of every kind mapped into this process: code,
/// data, and the allocator's own mappings for large buffers.
fn all_regions() -> usize {
    std::fs::read_to_string("/proc/self/maps")
        .expect("/proc/self/maps is readable")
        .lines()
        .count()
}

/// Every engine, in the provenance modes that build different code.
fn every_engine() -> Vec<Engine> {
    vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::Pull),
        Engine::Native(Provenance::PushPull),
        Engine::PureNative(Provenance::Raw),
        Engine::PureNative(Provenance::PushPull),
    ]
}

/// How many programs of a kind each engine builds and drops: enough
/// that one region kept per program exceeds [`DRIFT`], and few enough
/// that ten engines over every kind stay about a minute in a debug
/// build (40 took three).
const PROGRAMS: u64 = 12;

/// How far the region counts may drift over [`PROGRAMS`] programs: the
/// allocator maps and unmaps arenas of its own as the heap's shape
/// changes, but a program that keeps one region of its own past its
/// drop keeps [`PROGRAMS`] of them here, which is more than this.
const DRIFT: usize = 8;

/// Runs `cycle` (which builds, runs and drops programs of the kind
/// `kind` from the number it is given) [`PROGRAMS`] times on `engine`,
/// and asserts the process's regions, executable and all, are where
/// they were before, within [`DRIFT`].
fn assert_flat(kind: &str, engine: Engine, mut cycle: impl FnMut(u64)) {
    // The first programs map what the process keeps for good (the SIMD
    // kernels, lazily initialized tables, the allocator's arenas); the
    // baseline is taken after them.
    for n in 0..3 {
        cycle(1_000_000 + n);
    }
    let (code, all) = (executable_regions(), all_regions());
    for n in 1..=PROGRAMS {
        cycle(n);
    }
    let (code_after, all_after) = (executable_regions(), all_regions());
    eprintln!(
        "{kind} on {engine}: executable regions {code} before, {code_after} after \
         {PROGRAMS} programs; all regions {all} before, {all_after} after"
    );
    assert!(
        code_after <= code + DRIFT && all_after <= all + DRIFT,
        "{kind} on {engine}: {PROGRAMS} programs built and dropped kept regions mapped: \
         executable {code} before, {code_after} after; all {all} before, {all_after} after"
    );
}

/// A tile of projections, a projection nested in another, a branch in
/// a projection, and a JSON tile of nested projections, with a
/// constant that differs per build so no two builds are the same
/// program.
fn tile_program(n: u64) -> String {
    format!(
        "input cycle: u64\n\
         base := add(cycle, {n})\n\
         ks := for k in 1..{}\n\
         tile t : text := \"@for a in 0..3 sep \\\" \\\" {{@for b in 0..2 sep \\\",\\\" \
         {{${{a}}${{b}}:${{base}}@if a == b {{ = }} @else {{ ~ }}}}}}\"\n\
         tile f : text := \"[@for ks where {{k}} > 2 sep \\\",\\\" {{${{k}}}}]\"\n\
         tile j : json := {{\"rows\": [@for r in 0..2 {{ {{\"r\": ${{base + r}}, \
         \"cells\": [@for c in 0..3 {{ ${{r * 10 + c + {n}}} }}]}} }}]}}\n",
        4 + n % 5
    )
}

/// Builds a kernel of [`tile_program`], renders its tiles on it and on
/// a fork of it, and drops both.
fn render_tiles(engine: Engine, n: u64) {
    let source = tile_program(n);
    let mut k = compile(&source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
    k.put_coordinates(&[7]);
    let rendered: Vec<_> = ["t", "f", "j"].iter().map(|w| k.pull(w)).collect();
    let mut fork = k.fork();
    drop(k);
    fork.put_coordinates(&[7]);
    let forked: Vec<_> = ["t", "f", "j"].iter().map(|w| fork.pull(w)).collect();
    assert_eq!(rendered, forked, "{engine}: a fork renders as its kernel");
}

/// Programs every engine refuses, each partway through its build: a
/// tile whose projection compiled before a statement after it is
/// refused, a projection whose predicate reads a name nothing declares,
/// and a hole naming no wire after a projection that compiled.
fn refused_programs(n: u64) -> [String; 3] {
    [
        format!(
            "input cycle: u64\n\
             tile t : text := \"@for a in 0..3 sep \\\" \\\" {{${{a + {n}}}}}\"\n\
             bad := nofn(cycle)\n"
        ),
        format!(
            "input cycle: u64\n\
             tile t : json := [@for k in 0..{} where {{k}} > fznosuch {{ [${{k}}] }}]\n",
            n + 2
        ),
        format!(
            "input cycle: u64\n\
             tile t : text := \"@for a in 0..3 {{${{a + {n}}}}} ${{nowhere}}\"\n"
        ),
    ]
}

/// Builds each of [`refused_programs`] on `engine`, each of which must
/// be refused.
fn refuse(engine: Engine, n: u64) {
    for source in refused_programs(n) {
        assert!(
            compile(&source, &CompileOptions::default().engine(engine)).is_err(),
            "{engine}: the program must be refused\n{source}"
        );
    }
}

/// A fold whose body is a module of the program, a reducer over a
/// module, and an `any_of` over a node.
fn fold_program(n: u64) -> String {
    format!(
        "input cycle: u64\n\
         weight(i: u64, k: f64, c: u64) -> (w: f64) := {{\n    w := to_f64(i) * k + to_f64(c)\n}}\n\
         sample(i: u64) -> (x: f64) := {{\n    x := to_f64((i * 37 + {n}) % 101) / 7.0\n}}\n\
         s := fold(for i in 0..7, f64_add(_, _), 0.0, map: weight(i: _, k: 0.5, c: cycle))\n\
         sum := sum_of(for i in 0..5, map: sample)\n\
         any := any_of(for i in 0..{}, map: u64_gt(_, 3))\n",
        n + 3
    )
}

/// A stream whose carries fold growing, sliding, inverse-stepped and
/// split segments.
fn stream_program(n: u64) -> String {
    format!(
        "input cycle: u64\n\
         extern xs: stream(f64, keep: 8)\n\
         w := fold(for x in xs, welford_step, welford_init())\n\
         s := fold(for x in xs, welford_step, welford_init(), last: 4, unstep: welford_unstep)\n\
         r := fold(for x in xs, welford_step, welford_init(), last: 4)\n\
         seg := fold(for x in xs, f64_add(_, _), 0.0, split: n == 3, keep: 8)\n\
         open := stream_open(seg)\n\
         other := cycle + {n}\n"
    )
}

/// Builds a kernel of [`stream_program`], appends to its stream on it
/// and on a fork, and reads every carry.
fn run_stream(engine: Engine, n: u64) {
    let source = stream_program(n);
    let mut k = compile(&source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
    for x in 0..6 {
        k.append("xs", polydat::ast::Value::F64(x as f64))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
    }
    let mut fork = k.fork();
    fork.append("xs", polydat::ast::Value::F64(10.0))
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    for kernel in [&mut k, &mut fork] {
        kernel.put_coordinates(&[3]);
        for w in ["w.mean", "s.m2", "r.n", "seg", "open", "other"] {
            let _ = kernel.pull(w);
        }
    }
}

/// A `const` over an `extern` is a late constant: its kernel is
/// initialized again for each value set, relinking it to the node built
/// for that value.
fn run_late_constants(engine: Engine, n: u64) {
    let source = format!(
        "input cycle: u64\nextern length: u64 = {}\nconst n := length\n\
         lfsr := shuffle(cycle, size: n)\n",
        1000 + n
    );
    let k = compile(&source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
    let program = k.into_program();
    for length in [64 + n, 4096, 77] {
        let mut kernel = program.clone().create_uninitialized();
        kernel
            .set_input("length", polydat::ast::Value::U64(length))
            .expect("length is an extern");
        kernel.init().expect("initializes");
        kernel.put_coordinates(&[5]);
        let _ = kernel.pull("lfsr");
        let mut fork = kernel.fork();
        fork.put_coordinates(&[6]);
        let _ = fork.pull("lfsr");
    }
}

/// A child bound from a scope module whose body holds a tile with
/// nested projections, bound twice under a parent and forked.
fn bind_tile_children(parent: &dyn Kernel, engine: Engine, n: u64) {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("child"));
    b.body(BodyFragment::PolydatSource(tile_program(n)));
    let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e:?}"));
    for _ in 0..2 {
        let mut child = module
            .instantiate_under(parent, engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        child.put_coordinates(&[7]);
        let _ = child.pull("j");
        let mut fork = child.fork();
        drop(child);
        fork.put_coordinates(&[8]);
        let _ = fork.pull("t");
    }
}

/// Programs of every kind a host or a tile builds, successfully or
/// refused partway, built and dropped on every engine, return the
/// process's regions to where they were: tiles with projections and
/// nested projections and their forks, refused builds, fold bodies,
/// stream carries, late constants, and children bound from a module.
fn every_kind_of_program_returns_the_mappings_it_made() {
    let parent = compile(
        "input cycle: u64\nbase := 3\n",
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .expect("the parent compiles");
    // Tiles, whose render step once kept its program for good, on every
    // engine and provenance mode; the other kinds on one configuration
    // of each engine, since what holds their code does not vary with the
    // provenance mode and the full matrix took two minutes.
    for engine in every_engine() {
        assert_flat("tiles and their forks", engine, |n| render_tiles(engine, n));
    }
    for engine in [
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Native(Provenance::Raw),
        Engine::PureNative(Provenance::Raw),
    ] {
        assert_flat("refused builds", engine, |n| refuse(engine, n));
        assert_flat("fold bodies", engine, |n| {
            let source = fold_program(n);
            let mut k = compile(&source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
            k.put_coordinates(&[9]);
            for w in ["s", "sum", "any"] {
                let _ = k.pull(w);
            }
            let mut fork = k.fork();
            fork.put_coordinates(&[10]);
            let _ = fork.pull("s");
        });
        assert_flat("stream carries", engine, |n| run_stream(engine, n));
        assert_flat("late constants", engine, |n| run_late_constants(engine, n));
        assert_flat("children of a tile module", engine, |n| {
            bind_tile_children(parent.as_ref(), engine, n)
        });
    }
}

/// A scope module caches the program it built for each engine, so the
/// code of a child bound from it stays mapped while the module lives,
/// whether or not a child does, and goes when the module and its
/// children are gone.
fn a_scope_module_keeps_its_programs_code_until_it_is_dropped() {
    const MODULES: u64 = 50;
    const CHILDREN: usize = 4;
    let parent = compile(
        "input cycle: u64\nbase := 3\n",
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .expect("the parent compiles");
    for engine in [
        Engine::Native(Provenance::PushPull),
        Engine::PureNative(Provenance::PushPull),
    ] {
        let module_with_children = |n: u64| {
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("child"));
            b.body(BodyFragment::PolydatSource(format!(
                "input cycle: u64\nh := hash(cycle)\ns := mod(h, {})\n",
                1000 + n
            )));
            let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e:?}"));
            let children: Vec<Box<dyn Kernel>> = (0..CHILDREN)
                .map(|_| {
                    let mut child = module
                        .instantiate_under(parent.as_ref(), engine, &[])
                        .unwrap_or_else(|e| panic!("{engine}: {e}"));
                    child.put_coordinates(&[7]);
                    let _ = child.pull("s");
                    child
                })
                .collect();
            (module, children)
        };
        drop(module_with_children(0));
        let baseline = executable_regions();

        let (modules, children): (Vec<_>, Vec<_>) = (1..=MODULES).map(module_with_children).unzip();
        let while_held = executable_regions();
        assert!(
            while_held > baseline,
            "{engine}: {MODULES} live modules map no code beyond the baseline \
             ({baseline} regions before, {while_held} while held)"
        );

        // The children go; each module still holds the program it
        // built for the engine, and a child bound from it now runs
        // that program's code.
        drop(children);
        let modules_alone = executable_regions();
        assert_eq!(
            modules_alone, while_held,
            "{engine}: a module's cached program keeps its code mapped without a child"
        );
        let mut late = modules[0]
            .instantiate_under(parent.as_ref(), engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        late.put_coordinates(&[7]);
        let _ = late.pull("s");
        assert_eq!(
            executable_regions(),
            while_held,
            "{engine}: a child bound from a cached program maps no code of its own"
        );

        // The modules go while one child still runs their code.
        drop(modules);
        late.put_coordinates(&[8]);
        let _ = late.pull("s");
        drop(late);

        let after = executable_regions();
        eprintln!(
            "{engine}: scope modules: executable regions: {baseline} before, {while_held} with \
             {MODULES} modules held, {after} after they were dropped"
        );
        assert_eq!(
            after, baseline,
            "{engine}: executable regions did not return to the baseline after \
             {MODULES} scope modules and their children were dropped \
             ({baseline} before, {while_held} while held, {after} after)"
        );
    }
}

/// Kernels built and dropped on each engine that runs native code
/// leave the process's executable regions as they found them, and a
/// fork keeps its kernel's code mapped for as long as the fork lives.
fn kernels_and_forks_release_their_code() {
    const BUILDS: u64 = 200;
    let engines = [
        Engine::Interpreter(JitMode::Force),
        Engine::Native(Provenance::PushPull),
        Engine::Native(Provenance::Raw),
        Engine::PureNative(Provenance::PushPull),
        Engine::PureNative(Provenance::Raw),
    ];
    for engine in engines {
        // The first build maps what the process keeps for good (the
        // SIMD kernels, lazily initialized tables); the baseline is
        // taken after it.
        drop(build(engine, 0));
        let baseline = executable_regions();

        let mut held: Vec<Box<dyn Kernel>> = (1..=BUILDS).map(|n| build(engine, n)).collect();
        let while_held = executable_regions();
        assert!(
            while_held > baseline,
            "{engine}: {BUILDS} live kernels map no code beyond the baseline \
             ({baseline} regions before, {while_held} while held)"
        );

        // A fork shares its kernel's code, and keeps it mapped after
        // the kernel is gone.
        let mut fork = held.last().expect("kernels were built").fork();
        let expected = {
            let last = held.last_mut().expect("kernels were built");
            last.put_coordinates(&[11]);
            last.pull("s")
        };
        held.clear();
        fork.put_coordinates(&[11]);
        assert_eq!(
            fork.pull("s"),
            expected,
            "{engine}: a fork answers after its kernel is dropped"
        );
        drop(fork);

        let after = executable_regions();
        eprintln!(
            "{engine}: executable regions: {baseline} before, {while_held} with {BUILDS} \
             kernels held, {after} after they were dropped"
        );
        assert_eq!(
            after, baseline,
            "{engine}: executable regions did not return to the baseline after \
             {BUILDS} kernels were built and dropped \
             ({baseline} before, {while_held} while held, {after} after)"
        );
    }
}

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
//! kernels on each engine that runs native code.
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

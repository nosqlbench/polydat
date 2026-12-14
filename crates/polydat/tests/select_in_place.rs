// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! An `if` over two values held by reference selects one without
//! allocating, on every engine: `select_str` (both forms) and
//! `select_value`, which every `if` over strings, lists, JSON, byte
//! strings and the members of records of them builds.
//!
//! The interpreter's forms answer the chosen branch's shared buffer, and
//! a compiled engine's kit copies the chosen branch's elements into its
//! own scratch entry, which keeps its capacity
//! (`derive_support::select_slot_kit`). `select_str` took `String`s
//! and answered one, so each call copied both branches and the answer,
//! and `select_value` decoded both branches into values on a compiled
//! engine.
//!
//! The allocator counts here, so this file is a test binary of its own.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The system allocator, counting the allocations of the thread that
/// asks for them.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every call is forwarded to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

/// The interpreter with each cone mode, the closure tier and native in
/// every provenance mode each has, and pure native where the build has
/// it.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(mode));
        if mode != Provenance::Push && cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// One kind of branch a select carries: the program text that binds
/// the two branches `x` and `y`, and the read `n` of the last select
/// `r`, a one-slot value, so a read of it allocates nothing itself.
struct Branches {
    what: &'static str,
    bind: &'static str,
    read: &'static str,
    /// The allocations a native cone on the interpreter makes to hand
    /// one select's answer to the interpreter as a value: a cone
    /// decodes each of its members' outputs at its boundary
    /// (`marshal::decode_output`), one shared buffer for a string, a
    /// list's elements and its shared buffer, and both for a record of
    /// a string and a list. That is the cone's, whatever its members.
    cone_output: u64,
}

const BRANCHES: &[Branches] = &[
    Branches {
        what: "strings",
        bind: "extern x: str = \"the left branch\"\nextern y: str = \"right\"\n",
        read: "n := str_eq(r, x)\n",
        cone_output: 1,
    },
    Branches {
        what: "vec_u64 lists",
        bind: "extern x: vec_u64 = [1, 2, 3, 4]\nextern y: vec_u64 = [5, 6]\n",
        read: "n := vec_len_u64(r)\n",
        cone_output: 3,
    },
    Branches {
        what: "vec_str lists",
        bind: "extern x: vec_str = [\"a\", \"b\", \"c\"]\nextern y: vec_str = [\"d\"]\n",
        read: "n := vec_len_str(r)\n",
        cone_output: 3,
    },
    Branches {
        what: "records of a string and a list",
        bind: "type P := {s: str, v: vec_u64}\n\
               p(s: str, v: vec_u64) -> (s: str, v: vec_u64) := {\n    s := s\n    v := v\n}\n\
               extern xs: str = \"the left branch\"\nextern ys: str = \"right\"\n\
               extern xv: vec_u64 = [1, 2, 3, 4]\nextern yv: vec_u64 = [5, 6]\n\
               x := p(xs, xv)\ny := p(ys, yv)\n",
        read: "n := str_eq(r.s, xs) && vec_len_u64(r.v) > 3\n",
        cone_output: 4,
    },
];

/// `depth` selects in a chain over `branches`, each over the condition
/// `cond` of `cycle`, the last bound to `r`, and the read of `r`. Each
/// select takes the previous one and a branch, so the chain answers
/// `x` on a cycle the condition holds and `y` on one it does not.
fn program(branches: &Branches, cond: &str, depth: usize) -> String {
    let mut src = format!("input cycle: u64\n{}", branches.bind);
    src.push_str(&format!("c := {cond}\n"));
    src.push_str("r0 := if(c, x, y)\n");
    for i in 1..depth {
        src.push_str(&format!("r{i} := if(c, r{}, y)\n", i - 1));
    }
    src.push_str(&format!("r := r{}\n", depth - 1));
    src.push_str(branches.read);
    src
}

/// The conditions a select is built over: a `bool`, and an unsigned
/// integer read for its truth, which is `select_str`'s first form.
const CONDS: &[&str] = &["cycle % 2 == 0", "1 - cycle % 2"];

/// The allocations of `reads` reads of `n` on `k`, each after a put of
/// a new cycle, once the kernel has run both branches.
fn allocations_per_reads(k: &mut dyn Kernel, reads: u64) -> u64 {
    for cycle in 0..8u64 {
        k.put_coordinates(&[cycle]);
        k.pull("n");
    }
    let before = allocations();
    for cycle in 8..8 + reads {
        k.put_coordinates(&[cycle]);
        k.pull("n");
    }
    allocations() - before
}

/// No select allocates per call, on any engine, for any kind of branch
/// and either condition: a read of a chain of one select and of a chain
/// of sixteen allocate nothing at all. On the interpreter with native
/// cones, the selects run in a cone, and each further select costs only
/// the cone's handing of its answer to the interpreter
/// ([`Branches::cone_output`]); before, a `select_str` copied both
/// branches and its answer, and a `select_value` decoded both branches,
/// on every compiled engine.
#[test]
fn a_select_over_values_held_by_reference_allocates_nothing_per_call() {
    const READS: u64 = 64;
    for branches in BRANCHES {
        for cond in CONDS {
            for engine in engines() {
                let count = |depth: usize| {
                    let src = program(branches, cond, depth);
                    let mut k = compile(&src, &CompileOptions::default().engine(engine))
                        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
                    allocations_per_reads(k.as_mut(), READS)
                };
                let one = count(1);
                let sixteen = count(16);
                // A build without native code has no cones.
                if cfg!(feature = "jit") && engine == Engine::Interpreter(JitMode::Auto) {
                    assert_eq!(
                        sixteen - one,
                        15 * READS * branches.cone_output,
                        "{engine}: sixteen selects over {} on `{cond}` allocate {sixteen} times \
                         in {READS} reads, one select {one}",
                        branches.what
                    );
                    continue;
                }
                assert_eq!(
                    (one, sixteen),
                    (0, 0),
                    "{engine}: selects over {} on `{cond}` allocate per read",
                    branches.what
                );
            }
        }
    }
}

/// Every engine answers what the interpreter without cones answers, for
/// every kind of branch and both conditions, on cycles that take each
/// branch, the selects themselves read whole.
#[test]
fn a_select_over_values_held_by_reference_answers_alike_on_every_engine() {
    for branches in BRANCHES {
        for cond in CONDS {
            let src = program(branches, cond, 3);
            let reads: &[&str] = if branches.what.starts_with("records") {
                &["n", "r.s", "r.v", "r1.s", "r1.v"]
            } else {
                &["n", "r", "r1"]
            };
            let answers = |engine: Engine| -> Vec<Vec<Value>> {
                let mut k = compile(&src, &CompileOptions::default().engine(engine))
                    .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
                (0..6u64)
                    .map(|cycle| {
                        k.put_coordinates(&[cycle]);
                        reads.iter().map(|name| k.pull(name)).collect()
                    })
                    .collect()
            };
            let want = answers(Engine::Interpreter(JitMode::Off));
            // The chain answers `x` on a cycle the condition holds.
            assert_ne!(want[0][1], want[1][1], "{}: {src}", branches.what);
            for engine in engines() {
                assert_eq!(answers(engine), want, "{engine}: {}\n{src}", branches.what);
            }
        }
    }
}

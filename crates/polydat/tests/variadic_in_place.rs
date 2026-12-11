// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A variadic node over whole words reads its arguments in place, on
//! every engine (`derive_support::Variadic`, polydat_grammar.md §6.2).
//!
//! `min_u64` reads its `&[u64]` as the slot words themselves, and so,
//! now, do `min_i64` and `min_f64` (and the `max` forms): their
//! `Variadic<'_, i64>` and `Variadic<'_, f64>` are the same words read
//! as the element, with no list built per call. A compiled engine's
//! read of `min(a, b, c)` over `i64`s or `f64`s allocates as often as
//! the `u64` form's does, which is never on the closure tier, at every
//! arity, and answers what the interpreter answers.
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

/// The interpreter, the closure tier and native in every provenance
/// mode each has, and pure native where the build has it.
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

/// `r := {name}(…)` over `arity` arguments of the family `family`
/// (`u64`, `i64` or `f64`), each a value of `cycle` of its own.
fn program(name: &str, family: &str, arity: usize) -> String {
    let mut src = String::from("input cycle: u64\n");
    let mut args = Vec::new();
    for i in 0..arity {
        let m = 3 + i;
        let value = match family {
            "u64" => format!("mod(cycle, {m})"),
            "i64" => format!("to_i64(mod(cycle, {m})) - 2"),
            _ => format!("to_f64(mod(cycle, {m})) - 1.5"),
        };
        src.push_str(&format!("a{i} := {value}\n"));
        args.push(format!("a{i}"));
    }
    src.push_str(&format!("r := {name}({})\n", args.join(", ")));
    src
}

/// What `r` holds at `cycle`, computed here.
fn expected(name: &str, family: &str, arity: usize, cycle: u64) -> Value {
    let words = (0..arity).map(|i| cycle % (3 + i as u64));
    let pick_min = name == "min";
    match family {
        "u64" => {
            let mut it = words;
            let first = it.next().expect("an argument");
            Value::U64(it.fold(first, |a, b| if pick_min { a.min(b) } else { a.max(b) }))
        }
        "i64" => {
            let mut it = words.map(|w| w as i64 - 2);
            let first = it.next().expect("an argument");
            Value::I64(it.fold(first, |a, b| if pick_min { a.min(b) } else { a.max(b) }))
        }
        _ => {
            let mut it = words.map(|w| w as f64 - 1.5);
            let first = it.next().expect("an argument");
            Value::F64(it.fold(first, |a, b| if pick_min { a.min(b) } else { a.max(b) }))
        }
    }
}

/// The allocations of `reads` reads of `r` on `k`, each after a put of
/// a new cycle, once the kernel has run a few.
fn allocations_per_reads(k: &mut dyn Kernel, reads: u64) -> u64 {
    for cycle in 0..8u64 {
        k.put_coordinates(&[cycle]);
        k.pull("r");
    }
    let before = allocations();
    for cycle in 8..8 + reads {
        k.put_coordinates(&[cycle]);
        k.pull("r");
    }
    allocations() - before
}

/// Every form answers what it computes, at every arity, on every
/// engine.
#[test]
fn every_form_answers_at_every_arity_on_every_engine() {
    for name in ["min", "max"] {
        for family in ["u64", "i64", "f64"] {
            for arity in 1..=6 {
                let src = program(name, family, arity);
                for engine in engines() {
                    let mut k = compile(&src, &CompileOptions::default().engine(engine))
                        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
                    for cycle in 0..12u64 {
                        k.put_coordinates(&[cycle]);
                        assert_eq!(
                            k.pull("r"),
                            expected(name, family, arity, cycle),
                            "{engine}: cycle {cycle}\n{src}"
                        );
                    }
                }
            }
        }
    }
}

/// A read of an `i64` or `f64` form allocates as often as a read of the
/// `u64` form on the same engine, and never on the closure tier, which
/// runs the forms' compiled closures: the arguments are read in place.
#[test]
fn a_signed_or_float_form_allocates_as_the_u64_form_does() {
    const READS: u64 = 64;
    for name in ["min", "max"] {
        for arity in [1, 3, 5] {
            for engine in engines() {
                let count = |family: &str| {
                    let src = program(name, family, arity);
                    let mut k = compile(&src, &CompileOptions::default().engine(engine))
                        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
                    allocations_per_reads(k.as_mut(), READS)
                };
                let unsigned = count("u64");
                for family in ["i64", "f64"] {
                    let n = count(family);
                    assert!(
                        n <= unsigned,
                        "{engine}: {name} over {arity} {family}s allocates {n} times in \
                         {READS} reads, the u64 form {unsigned}"
                    );
                    if matches!(engine, Engine::Closures(_)) {
                        assert_eq!(
                            n, 0,
                            "{engine}: {name} over {arity} {family}s allocates per read"
                        );
                    }
                }
            }
        }
    }
}

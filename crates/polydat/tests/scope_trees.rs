// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Scope trees on all four engines (native_scope_trees.md §8).
//!
//! A host that runs workloads as a tree of scopes (params, a `set:`
//! scope, a phase, fibers, per-op children, iteration children) builds
//! it through the `Kernel` trait alone, on whichever engines it names,
//! and gets the same answers everywhere. Each test here is written in
//! the host's terms and runs every parent engine against every child
//! engine, so a tree mid-migration, part interpreter and part compiled,
//! is covered too. Where a shape leaves an extern with no value, pure
//! native refuses a pull that reads it rather than answer `None`, and
//! the test asserts that refusal.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::kernel::interp::KernelLookup;
use polydat::kernel::interp::Lookup as _;
use polydat::kernel::subcontext::{
    BodyFragment, Child, RootMarker, ScopeModule, SourceContext, SubcontextBuilder,
};
use polydat::kernel::{bind_under, propagate_inputs};
use polydat::{Engine, JitMode, Kernel, Provenance};

fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
        Engine::Closures(Provenance::Raw),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    all
}

fn compile(src: &str, engine: Engine) -> Box<dyn Kernel> {
    polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

/// A module of `source` built under `parent`.
fn module(parent: &dyn Kernel, label: &str, source: &str) -> ScopeModule<Child<RootMarker>> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new(label));
    b.body(BodyFragment::PolydatSource(source.to_string()));
    b.finalize().unwrap_or_else(|e| panic!("{label}: {e:?}"))
}

fn str_value(s: &str) -> Value {
    Value::Str(s.into())
}

/// Pulling `output` on a pure native kernel whose extern `unset` has no
/// value is refused with a panic naming the extern.
fn assert_refuses_unset(kernel: &mut dyn Kernel, output: &str, unset: &str, pair: &str) {
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.pull(output)))
        .expect_err("pure native refuses an unset extern");
    let message = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        message.contains(&format!("extern '{unset}'")) && message.contains("pure native"),
        "{pair}: {message}"
    );
}

const ROOT: &str = "const mode := \"default\"\nconst size := \"small\"\nextern shard: u64 = 3\n";
const SET: &str = "extern size: str\nconst mode := \"mode_for_{size}\"\n";
const PHASE: &str = "input cycle: u64\nextern mode: str\nextern size: str\n\
                     extern shard: u64\nextern retries: u64 = 2\n\
                     label := \"{mode}/{size}/{shard}\"\ntries := u64_add(retries, cycle)\n";
const ITER: &str = "extern mode: str\nextern i: u64\nrow := \"{mode}-{i}\"\n";

/// params root → `set:` scope → phase → fork → iteration child, the
/// shape nmbrs builds, with a const in the `set:` scope that shadows a
/// parameter, a parameter carried by
/// `propagate_inputs`, a reset, and an iteration binding.
#[test]
fn a_scope_tree_answers_alike_on_every_engine_pair() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let root = compile(ROOT, parent_engine);

            let set = module(root.as_ref(), "set", SET)
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(
                KernelLookup::new(set.as_ref()).lookup("mode"),
                Some(str_value("mode_for_small")),
                "{pair}: the set scope's own const"
            );

            let mut phase = module(set.as_ref(), "phase", PHASE)
                .instantiate_under(set.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            propagate_inputs(root.as_ref(), phase.as_mut())
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            phase.put_coordinates(&[1]);
            assert_eq!(
                phase.pull("label"),
                str_value("mode_for_small/small/3"),
                "{pair}: the phase reads the shadowing const and the propagated parameter"
            );

            // A fork carries the state and the program.
            let mut fiber = phase.fork();
            assert_eq!(fiber.program_id(), phase.program_id(), "{pair}");
            assert_eq!(
                fiber.pull("label"),
                str_value("mode_for_small/small/3"),
                "{pair}"
            );

            // A reset puts externs back and leaves coordinates alone.
            polydat::kernel::Assigner::bind(fiber.as_mut(), &[], &[], &["retries"])
                .and_then(|mut extern_| extern_.set_at(0, Value::U64(9)))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(
                fiber.pull("tries"),
                Value::U64(10),
                "{pair}: after the write"
            );
            fiber.reset_inputs();
            assert_eq!(fiber.input_value("retries"), Some(Value::U64(2)), "{pair}");
            // The reset clears `mode`, `size`, and `shard`, which the
            // parents filled and which have no default. `tries` reads
            // none of them, so every engine serves it.
            assert_eq!(
                fiber.pull("tries"),
                Value::U64(3),
                "{pair}: after the reset"
            );
            if matches!(child_engine, Engine::PureNative(_)) {
                // `label` reads all three: pure native code cannot carry
                // the `None`, so a pull of `label` is refused, naming
                // the first unset one, until every one is set again.
                for (name, value) in [
                    ("mode", str_value("set")),
                    ("size", str_value("set")),
                    ("shard", Value::U64(0)),
                ] {
                    assert_refuses_unset(fiber.as_mut(), "label", name, &pair);
                    fiber
                        .set_input(name, value)
                        .unwrap_or_else(|e| panic!("{pair}: {e}"));
                }
                assert_eq!(
                    fiber.pull("label"),
                    str_value("set/set/0"),
                    "{pair}: once every extern is set again"
                );
            }
            assert_eq!(
                fiber.input_value("cycle"),
                Some(Value::U64(1)),
                "{pair}: the coordinate"
            );

            // The fork's writes are its own.
            assert_eq!(phase.pull("tries"), Value::U64(3), "{pair}: the original");

            // An iteration child per tuple.
            let iter = module(phase.as_ref(), "iter", ITER);
            for i in 0..3u64 {
                let mut child = iter
                    .instantiate_under(phase.as_ref(), child_engine, &[("i".into(), Value::U64(i))])
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(
                    child.pull("row"),
                    str_value(&format!("mode_for_small-{i}")),
                    "{pair}: iteration {i}"
                );
            }
        }
    }
}

/// A plan of pre-resolved indices, sealed on a program's identity,
/// holds for every kernel bound from that program and every fork, and
/// a second compile of the same source is a different program.
#[test]
fn program_identity_seals_a_plan_across_binds_and_forks() {
    for engine in engines() {
        let parent = compile(ROOT, engine);
        let child_src = "extern shard: u64\nout := u64_add(shard, 1)\n";
        let program = compile(child_src, engine).into_program();
        let bound = bind_under(parent.as_ref(), program.clone(), &[]).expect("binds");
        assert_eq!(bound.program_id(), program.program_id(), "{engine}");
        assert_eq!(bound.fork().program_id(), program.program_id(), "{engine}");
        let again = compile(child_src, engine).into_program();
        assert_ne!(again.program_id(), program.program_id(), "{engine}");
    }
}

/// The analysis program a module holds and every engine's kernel of it
/// agree on input and output positions, so an index resolved on one is
/// valid on the other.
#[test]
fn a_module_s_program_and_its_kernels_agree_on_positions() {
    let root = compile(ROOT, Engine::Interpreter(JitMode::Auto));
    let phase = module(root.as_ref(), "phase", PHASE);
    let inputs: Vec<String> = phase.program().input_names();
    let outputs: Vec<String> = phase
        .program()
        .output_names()
        .into_iter()
        .map(String::from)
        .collect();
    for engine in engines() {
        let kernel = phase
            .instantiate_under(root.as_ref(), engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(kernel.input_names(), inputs, "{engine}: inputs");
        assert_eq!(kernel.output_names(), outputs, "{engine}: outputs");
        assert_eq!(kernel.coord_count(), 1, "{engine}: `cycle`");
        assert_eq!(
            kernel.input_default("retries"),
            Some(Value::U64(2)),
            "{engine}"
        );
    }
}

/// A value the child's declared input refuses is an error naming both,
/// not a skip.
#[test]
fn propagate_inputs_reports_a_refusal() {
    for engine in engines() {
        let parent = compile("extern shard: str = \"a\"\n", engine);
        let mut child = compile("extern shard: u64 = 1\nout := shard\n", engine);
        let err = propagate_inputs(parent.as_ref(), child.as_mut())
            .expect_err("a string into a u64 input");
        assert!(format!("{err}").contains("shard"), "{engine}: {err}");
        assert!(
            matches!(
                &err,
                polydat::kernel::WriteError::FromParent { slot, expected, got }
                    if slot == "shard"
                        && *expected == polydat::ast::PortType::U64
                        && *got == polydat::ast::PortType::Str
            ),
            "{engine}: {err:?}"
        );
    }
}

/// `propagate_inputs` copies as every binder copy does
/// (input_variance.md §7), on every engine: an input whose type was
/// inferred takes the parent's value converted through the catalog, or
/// refuses one the catalog cannot convert; a converted input takes the
/// value as written and its converter converts it.
#[test]
fn propagate_inputs_copies_by_the_binder_s_rule() {
    use polydat::dsl::compile::{CompileOptions, InputVariance};
    let child_src = "extern shard: u64 = 1\nout := u64_add(shard, 1)\n";
    let inferred = |engine: Engine, variance: InputVariance| {
        let options = CompileOptions::default()
            .engine(engine)
            .input_variance(variance)
            .inferred_externs(vec!["shard".to_string()]);
        polydat::dsl::compile(child_src, &options)
            .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"))
    };
    for engine in engines() {
        // Inferred and not converted: the catalog converts the copy.
        let parent = compile("extern shard: str = \"7\"\n", engine);
        let mut child = inferred(engine, InputVariance::Fixed);
        propagate_inputs(parent.as_ref(), child.as_mut())
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.input_value("shard"), Some(Value::U64(7)), "{engine}");
        assert_eq!(child.pull("out"), Value::U64(8), "{engine}");

        // A value the catalog cannot convert is refused, not a panic.
        let parent = compile("extern shard: str = \"seven\"\n", engine);
        let mut child = inferred(engine, InputVariance::Fixed);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            propagate_inputs(parent.as_ref(), child.as_mut())
        }))
        .unwrap_or_else(|_| panic!("{engine}: the copy panicked"));
        let err = outcome.expect_err("text that is not a number into a u64 input");
        assert!(
            matches!(
                &err,
                polydat::kernel::WriteError::FromParent { slot, expected, got }
                    if slot == "shard"
                        && *expected == polydat::ast::PortType::U64
                        && *got == polydat::ast::PortType::Str
            ),
            "{engine}: {err:?}"
        );
        assert_eq!(child.input_value("shard"), Some(Value::U64(1)), "{engine}");

        // Converted: the slot holds the parent's text, the converter
        // converts it.
        let parent = compile("extern shard: str = \"7\"\n", engine);
        let mut child = inferred(engine, InputVariance::Warn);
        propagate_inputs(parent.as_ref(), child.as_mut())
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.input_value("shard"), Some(str_value("7")), "{engine}");
        assert_eq!(child.pull("out"), Value::U64(8), "{engine}");
    }
}

/// A Rule 2 write-through commits into the parent's shared cell on
/// every engine.
#[test]
fn a_write_through_commits_into_the_parent_s_cell() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile("input cycle: u64\nshared total := 0\n", parent_engine);
            let mut b = SubcontextBuilder::under(root.as_ref());
            b.context(SourceContext::new("op"));
            b.body(BodyFragment::PolydatSource(
                "input cycle: u64\n".to_string(),
            ));
            b.add_result_bindings("total := u64_add(total, 5)\n")
                .unwrap_or_else(|e| panic!("{pair}: {e:?}"));
            let op = b.finalize().unwrap_or_else(|e| panic!("{pair}: {e:?}"));
            let mut child = op
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            child.put_coordinates(&[0]);
            child
                .commit_write_throughs()
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            root.put_coordinates(&[0]);
            assert_eq!(root.pull("total"), Value::U64(5), "{pair}");
        }
    }
}

/// A child bound to a parent's output reads `None` until the parent
/// computes it, then what the parent computed, whether the parent was
/// pulled by name or by index, on every engine pair. The link is live:
/// each pull of the parent reaches what the child computes from it,
/// and an output of the child that does not read it keeps its value.
#[test]
fn a_parent_s_output_reaches_its_child_by_either_pull() {
    let parent_src = "input cycle: u64\ntotal := u64_add(cycle, 20)\n";
    let child_src = "input cycle: u64\nextern total: u64\nnext := u64_add(total, 1)\n\
                     own := u64_add(cycle, 5)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            for by_index in [false, true] {
                let how = if by_index { "by index" } else { "by name" };
                let mut root = compile(parent_src, parent_engine);
                let mut child = module(root.as_ref(), "op", child_src)
                    .instantiate_under(root.as_ref(), child_engine, &[])
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(
                    child.input_value("total"),
                    Some(Value::None),
                    "{pair}: before the parent computes it"
                );
                child.put_coordinates(&[0]);
                for (cycle, expected) in [(1u64, 21u64), (2, 22)] {
                    root.put_coordinates(&[cycle]);
                    let value = if by_index {
                        polydat::kernel::Accessor::bind(root.as_mut(), &["total"])
                            .expect("an output")
                            .pull_at(0)
                    } else {
                        root.pull("total")
                    };
                    assert_eq!(value, Value::U64(expected), "{pair}");
                    assert_eq!(
                        child.input_value("total"),
                        Some(Value::U64(expected)),
                        "{pair}: after a pull {how}"
                    );
                    assert_eq!(
                        child.pull("next"),
                        Value::U64(expected + 1),
                        "{pair}: the child reads cycle {cycle} {how}"
                    );
                    assert_eq!(child.pull("own"), Value::U64(5), "{pair}: {how}");
                }
            }
        }
    }
}

/// A child bound after its parent computed an output reads that value
/// from the start, on every engine pair.
#[test]
fn a_child_bound_after_the_parent_computes_reads_the_value() {
    let parent_src = "input cycle: u64\ntotal := u64_add(cycle, 20)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(parent_src, parent_engine);
            root.put_coordinates(&[4]);
            assert_eq!(root.pull("total"), Value::U64(24), "{pair}");
            let mut child = module(
                root.as_ref(),
                "op",
                "input cycle: u64\nextern total: u64\nnext := u64_add(total, 1)\n",
            )
            .instantiate_under(root.as_ref(), child_engine, &[])
            .unwrap_or_else(|e| panic!("{pair}: {e}"));
            child.put_coordinates(&[0]);
            assert_eq!(child.pull("next"), Value::U64(25), "{pair}");
        }
    }
}

/// One parent shared across threads, with children bound and forks
/// taken under it from all of them at once.
#[test]
fn many_threads_bind_and_fork_under_one_shared_parent() {
    for engine in engines() {
        let mut root = compile(ROOT, engine);
        root.put_coordinates(&[0][..root.coord_slots().min(1)]);
        let root: std::sync::Arc<dyn Kernel> = root.into();
        let iter = std::sync::Arc::new(module(
            root.as_ref(),
            "iter",
            "extern mode: str\nextern i: u64\nrow := \"{mode}-{i}\"\n",
        ));
        let handles: Vec<_> = (0..8u64)
            .map(|t| {
                let root = root.clone();
                let iter = iter.clone();
                std::thread::spawn(move || {
                    let mut child = iter
                        .instantiate_under(root.as_ref(), engine, &[("i".into(), Value::U64(t))])
                        .expect("binds");
                    let row = child.pull("row");
                    let mut fork = root.fork();
                    (row, fork.pull("mode"))
                })
            })
            .collect();
        for (t, h) in handles.into_iter().enumerate() {
            let (row, mode) = h.join().expect("no panic");
            assert_eq!(row, str_value(&format!("default-{t}")), "{engine}");
            assert_eq!(mode, str_value("default"), "{engine}");
        }
    }
}

/// A child built from source under a parent, through
/// `PolydatMatter::build_under` or a scope's `spawn`, runs on the
/// parent's engine and reads the parent's values.
#[test]
fn a_subscope_and_a_spawned_child_run_on_the_parent_s_engine() {
    use polydat::kernel::subcontext::{ChildName, PolydatMatter, wrap_root_kernel};
    let child_src = "input cycle: u64\nextern base: u64\nout := base + 1\n";
    for engine in engines() {
        let parent = compile("input cycle: u64\nconst base := 41\n", engine);
        let matter = PolydatMatter::builder()
            .label("child")
            .source(child_src)
            .build()
            .unwrap();
        let mut child = matter
            .build_under(parent.as_ref())
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.engine(), engine, "build_under");
        child.put_coordinates(&[0]);
        assert_eq!(child.pull("out"), Value::U64(42), "{engine}");

        let root = wrap_root_kernel(parent, "root");
        let mut b = root.subcontext_builder();
        b.context(SourceContext::new("spawned"));
        b.body(BodyFragment::PolydatSource(child_src.to_string()));
        let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e}"));
        let spawned = root
            .spawn(ChildName::phase("spawned"), module)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut inner = spawned.lock_inner();
        assert_eq!(inner.engine(), engine, "spawn");
        inner.put_coordinates(&[0]);
        assert_eq!(inner.pull("out"), Value::U64(42), "{engine}");
    }
}

/// A kernel of `source` on `engine`, bound under `parent` by the spawn
/// binder.
fn bind(parent: &dyn Kernel, source: &str, engine: Engine, pair: &str) -> Box<dyn Kernel> {
    bind_under(parent, compile(source, engine).into_program(), &[])
        .unwrap_or_else(|e| panic!("{pair}: {e}"))
}

const GRANDPARENT_SHARED: &str = "input cycle: u64\nshared x := 7\n";
const READS_X: &str = "input cycle: u64\nextern x: u64\nv := u64_add(x, 0)\n";
const READS_X_TOO: &str = "input cycle: u64\nextern x: u64\nw := u64_add(x, 1)\n";

/// The nearest declaration of a name is what a scope below reads: a
/// parent's computed output `x` shadows a grandparent's `shared x`, so
/// the child binds the parent's broadcast cell, read-only, and carries
/// that cell to a grandchild that reads `x` too. The grandparent's
/// register is not reached from below the parent, and a write to it
/// does not reach the child. Every engine pair, alternating down the
/// tree.
#[test]
fn a_computed_output_shadows_an_ancestor_s_shared_cell() {
    for outer in engines() {
        for inner in engines() {
            let pair = format!("{outer} → {inner}");
            let mut grandparent = compile(GRANDPARENT_SHARED, outer);
            let mut parent = bind(
                grandparent.as_ref(),
                "input cycle: u64\nx := u64_add(cycle, 100)\n",
                inner,
                &pair,
            );
            let mut child = bind(parent.as_ref(), READS_X, outer, &pair);
            let mut grandchild = bind(child.as_ref(), READS_X_TOO, inner, &pair);
            child.put_coordinates(&[0]);
            grandchild.put_coordinates(&[0]);
            for cycle in [1u64, 2] {
                parent.put_coordinates(&[cycle]);
                assert_eq!(parent.pull("x"), Value::U64(100 + cycle), "{pair}");
                assert_eq!(
                    child.pull("v"),
                    Value::U64(100 + cycle),
                    "{pair}: the child reads the parent's x, not the grandparent's"
                );
                assert_eq!(
                    grandchild.pull("w"),
                    Value::U64(101 + cycle),
                    "{pair}: the grandchild reads the parent's x through the child"
                );
            }
            grandparent
                .set_input("x", Value::U64(1000))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            grandparent.put_coordinates(&[0]);
            assert_eq!(grandparent.pull("x"), Value::U64(1000), "{pair}");
            assert_eq!(child.pull("v"), Value::U64(102), "{pair}: after the write");
            assert!(
                matches!(
                    child.set_input("x", Value::U64(5)),
                    Err(polydat::kernel::WriteError::ReadOnly { .. })
                ),
                "{pair}: the parent's broadcast cell is read-only below it"
            );
        }
    }
}

/// A parent's `const x` shadows a grandparent's `shared x` the same
/// way: the child and the grandchild read the const.
#[test]
fn a_const_shadows_an_ancestor_s_shared_cell() {
    for outer in engines() {
        for inner in engines() {
            let pair = format!("{outer} → {inner}");
            let grandparent = compile(GRANDPARENT_SHARED, outer);
            let parent = bind(grandparent.as_ref(), "const x := 50\n", inner, &pair);
            let mut child = bind(parent.as_ref(), READS_X, outer, &pair);
            let mut grandchild = bind(child.as_ref(), READS_X_TOO, inner, &pair);
            child.put_coordinates(&[0]);
            grandchild.put_coordinates(&[0]);
            assert_eq!(child.pull("v"), Value::U64(50), "{pair}");
            assert_eq!(grandchild.pull("w"), Value::U64(51), "{pair}");
        }
    }
}

/// A shadowed cell stops at the scope that declares the name: below a
/// parent whose computed `x` shadows the grandparent's `shared x`, a
/// child that does not name `x` carries neither, so a grandchild that
/// reads `x` holds no value for it.
#[test]
fn a_shadowed_cell_does_not_pass_a_silent_scope() {
    for outer in engines() {
        for inner in engines() {
            let pair = format!("{outer} → {inner}");
            let grandparent = compile(GRANDPARENT_SHARED, outer);
            let mut parent = bind(
                grandparent.as_ref(),
                "input cycle: u64\nx := u64_add(cycle, 100)\n",
                inner,
                &pair,
            );
            let child = bind(parent.as_ref(), "input cycle: u64\n", outer, &pair);
            let grandchild = bind(child.as_ref(), READS_X_TOO, inner, &pair);
            parent.put_coordinates(&[1]);
            assert_eq!(parent.pull("x"), Value::U64(101), "{pair}");
            assert_eq!(
                grandchild.input_value("x"),
                Some(Value::None),
                "{pair}: the grandparent's register is shadowed"
            );
        }
    }
}

/// A comprehension traversal binds one kernel per tuple under a parent
/// of any engine, and a tuple the binder refuses is an error to
/// whoever drives the traversal, naming the tuple, not a panic: a
/// parent value the kernel's declared input refuses (`FromParent`,
/// `OutOfRange`) and a tuple element the kernel does not declare
/// (`UnknownWire`). The stream and the one-shot surface agree, and a
/// kernel that takes everything binds.
#[test]
fn a_traversal_reports_a_refused_binding() {
    use polydat::KernelError;
    use polydat::iteration::comprehension::Comprehension;
    use polydat::iteration::comprehension::runtime::RuntimeError;
    use polydat::iteration::comprehension::source::{LiteralValue, Source};
    use polydat::iteration::comprehension::surfaces::{PolydatKernelScope, compile as traversal};
    use polydat::kernel::WriteError;
    use std::sync::Arc;

    let clause = Comprehension::clause(
        "k",
        Source::Literal {
            values: vec![LiteralValue::Int(1), LiteralValue::Int(2)],
        },
    );
    let compiled = traversal(&clause).expect("compiles");
    let canonical = |src: &str| {
        Arc::new(
            polydat::dsl::compile_interpreter(src, &polydat::dsl::CompileOptions::default())
                .expect("the canonical compiles"),
        )
    };
    type Refusal = fn(&KernelError) -> bool;
    let cases: [(&str, &str, Refusal); 3] = [
        (
            "const x := \"text\"\n",
            "extern k: u64\nextern x: u64\nv := u64_add(x, k)\n",
            |e| matches!(e, KernelError::Write(WriteError::FromParent { slot, .. }) if slot == "x"),
        ),
        (
            "const x := 300\n",
            "extern k: u64\nextern x: u8\nv := u64_add(x, k)\n",
            |e| matches!(e, KernelError::Write(WriteError::OutOfRange { slot, .. }) if slot == "x"),
        ),
        (
            "const x := 1\n",
            "extern x: u64\nv := u64_add(x, 1)\n",
            |e| matches!(e, KernelError::Write(WriteError::UnknownWire { .. })),
        ),
    ];
    for engine in engines() {
        for (parent_src, canonical_src, refused) in cases {
            let parent: Arc<dyn Kernel> = compile(parent_src, engine).into();
            let scope = PolydatKernelScope::new(canonical(canonical_src), parent);
            let items: Vec<_> = compiled.scoped_kernel_stream(scope.clone()).collect();
            assert_eq!(items.len(), 2, "{engine}: {canonical_src}");
            for item in items {
                match item {
                    Err(RuntimeError::ScopeBind { coords, error }) => {
                        assert!(refused(&error), "{engine}: {canonical_src}: {error}");
                        assert_eq!(coords.bindings.len(), 1, "{engine}");
                        assert_eq!(coords.bindings[0].0, "k", "{engine}");
                    }
                    Err(other) => panic!("{engine}: {canonical_src}: {other}"),
                    Ok(_) => panic!("{engine}: {canonical_src}: bound"),
                }
            }
            let mut stream = compiled.scoped_kernel_stream(scope.clone());
            assert!(
                matches!(stream.advance(), Err(RuntimeError::ScopeBind { .. })),
                "{engine}: advance"
            );
            assert!(
                matches!(stream.advance(), Err(RuntimeError::ScopeBind { .. })),
                "{engine}: the next tuple is bound after a refusal"
            );
            assert!(matches!(stream.advance(), Ok(None)), "{engine}: ended");
            let coords = polydat::iteration::comprehension::strategies::Tuple::new().with(
                "k",
                polydat::iteration::comprehension::strategies::TupleValue::U64(1),
            );
            assert!(
                matches!(
                    compiled.scope_once(&scope, &coords),
                    Err(RuntimeError::ScopeBind { .. })
                ),
                "{engine}: one-shot"
            );
        }

        // A kernel that takes the parent's value and the tuple binds.
        let parent: Arc<dyn Kernel> = compile("const x := 5\n", engine).into();
        let scope = PolydatKernelScope::new(
            canonical("extern k: u64\nextern x: u64\nv := u64_add(x, k)\n"),
            parent,
        );
        let values: Vec<Value> = compiled
            .scoped_kernel_stream(scope)
            .map(|item| {
                let kernel = item.unwrap_or_else(|e| panic!("{engine}: {e}"));
                Arc::try_unwrap(kernel.scoped)
                    .expect("the stream hands over its only reference")
                    .pull("v")
                    .clone()
            })
            .collect();
        assert_eq!(values, vec![Value::U64(6), Value::U64(7)], "{engine}");
    }
}

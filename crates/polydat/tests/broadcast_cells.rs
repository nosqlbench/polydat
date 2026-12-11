// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Broadcast cells and `shared` registers across a parent and its
//! children, on every engine and every parent × child engine pair
//! (cross_fiber_invalidation.md §3.1, scope_model.md §4 to §6,
//! wire_materialization.md §3).
//!
//! The rule of a broadcast cell is one on every engine: the first ask
//! gives the cell the output's current value, or `None` when the output
//! is not current, under a lock; from then on every pull of the output
//! publishes through it, whether or not a descendant still holds it; a
//! later ask returns the cell as it is. Only the parent writes it.

use std::sync::{Arc, Barrier};

use polydat::ast::{PortType, Value};
use polydat::dsl::compile::CompileOptions;
use polydat::kernel::subcontext::{
    BodyFragment, Child, ParentView, RootMarker, ScopeModule, SourceContext, SubcontextBuilder,
};
use polydat::kernel::{CellRole, SharedCell, SharedCellError, WriteError};
use polydat::{Engine, JitMode, Kernel, Provenance};

fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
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

const PARENT: &str = "input cycle: u64\ntotal := u64_add(cycle, 20)\n";
const CHILD: &str = "input cycle: u64\nextern total: u64\nnext := u64_add(total, 1)\n";

/// The value of the child's input `total`, as the child holds it.
fn total_of(child: &dyn Kernel) -> Option<Value> {
    child.input_value("total")
}

/// Children bound at once from many threads under one parent shared in
/// an `Arc` each read the parent's current value: the first ask is
/// decided under a lock, so no thread is handed the cell before it holds
/// what the first ask gave it (C1a). Run many rounds, so the asks
/// overlap.
#[test]
fn children_bound_at_once_read_the_parent_s_current_value() {
    for engine in engines() {
        for round in 0..48 {
            let mut root = compile(PARENT, engine);
            root.put_coordinates(&[4]);
            assert_eq!(root.pull("total"), Value::U64(24), "{engine}");
            let root: Arc<dyn Kernel> = root.into();
            let child = Arc::new(module(root.as_ref(), "op", CHILD));
            let barrier = Arc::new(Barrier::new(8));
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let (root, child, barrier) = (root.clone(), child.clone(), barrier.clone());
                    std::thread::spawn(move || {
                        barrier.wait();
                        let kid = child
                            .instantiate_under(
                                root.as_ref(),
                                Engine::Interpreter(JitMode::Off),
                                &[],
                            )
                            .expect("binds");
                        total_of(kid.as_ref())
                    })
                })
                .collect();
            for h in handles {
                assert_eq!(
                    h.join().expect("no panic"),
                    Some(Value::U64(24)),
                    "{engine}, round {round}: every child reads the parent's pull"
                );
            }
        }
    }
}

/// The binder's ask itself, made at once from many threads of one parent
/// in an `Arc`: every thread is handed the cell holding the parent's
/// pull (C1a). The asks are the whole of each thread's work, so they
/// overlap.
#[test]
fn concurrent_first_asks_hand_out_the_current_value() {
    for engine in engines() {
        let program = compile(PARENT, engine).into_program();
        for round in 0..400 {
            let mut root = program.clone().create_kernel();
            root.put_coordinates(&[4]);
            assert_eq!(root.pull("total"), Value::U64(24), "{engine}");
            let root: Arc<dyn Kernel> = root.into();
            let barrier = Arc::new(Barrier::new(8));
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let (root, barrier) = (root.clone(), barrier.clone());
                    std::thread::spawn(move || {
                        barrier.wait();
                        let cell = root.output_cell("total").expect("a cell");
                        cell.snapshot().value
                    })
                })
                .collect();
            for h in handles {
                assert_eq!(
                    h.join().expect("no panic"),
                    Value::U64(24),
                    "{engine}, round {round}"
                );
            }
        }
    }
}

/// A child bound after an earlier one left, with a pull and then an
/// unpulled write between, reads the parent's last pull: every pull
/// publishes once a descendant has asked, whether or not one still
/// holds the cell, and a later ask returns the cell as it is (C1b).
#[test]
fn a_late_child_reads_the_parent_s_last_pull() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(PARENT, parent_engine);
            let child = module(root.as_ref(), "op", CHILD);
            root.put_coordinates(&[1]);
            assert_eq!(root.pull("total"), Value::U64(21), "{pair}");
            let a = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(total_of(a.as_ref()), Some(Value::U64(21)), "{pair}: A");
            drop(a);
            root.put_coordinates(&[2]);
            assert_eq!(root.pull("total"), Value::U64(22), "{pair}");
            // Written, not pulled.
            root.put_coordinates(&[3]);
            let b = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(
                total_of(b.as_ref()),
                Some(Value::U64(22)),
                "{pair}: B reads the last pull"
            );
        }
    }
}

/// A cell first asked for after a write the output has not been pulled
/// since holds `None` on every engine, and the pull after it publishes;
/// one asked for with nothing written since the pull holds the pull's
/// value (C2).
#[test]
fn a_cell_first_asked_after_a_write_holds_none() {
    for engine in engines() {
        let mut k = compile(PARENT, engine);
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("total"), Value::U64(21), "{engine}");
        k.put_coordinates(&[2]);
        let cell = k.output_cell("total").expect("a computed output's cell");
        assert_eq!(cell.role(), CellRole::Broadcast, "{engine}");
        assert_eq!(cell.snapshot().value, Value::None, "{engine}: not current");
        assert_eq!(k.pull("total"), Value::U64(22), "{engine}");
        assert_eq!(cell.snapshot().value, Value::U64(22), "{engine}: the pull");

        // Put alone, rather than all the coordinates together.
        let mut k = compile(PARENT, engine);
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("total"), Value::U64(21), "{engine}");
        polydat::kernel::Assigner::bind(k.as_mut(), &["cycle"], &[], &[])
            .expect("a coordinate")
            .put_at(0, 5);
        let cell = k.output_cell("total").expect("a computed output's cell");
        assert_eq!(cell.snapshot().value, Value::None, "{engine}: after a put");

        let mut k = compile(PARENT, engine);
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("total"), Value::U64(21), "{engine}");
        let cell = k.output_cell("total").expect("a computed output's cell");
        assert_eq!(cell.snapshot().value, Value::U64(21), "{engine}: current");
    }
}

/// An output that read a `shared` register is not current once another
/// holder publishes to the register: a cell first asked for then holds
/// `None` on every engine.
#[test]
fn a_cell_first_asked_after_a_register_moved_holds_none() {
    let src = "input cycle: u64\nshared s := 1\ntotal := u64_add(s, 20)\n";
    for engine in engines() {
        let mut k = compile(src, engine);
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("total"), Value::U64(21), "{engine}");
        k.shared_cells()[0]
            .publish(Value::U64(2))
            .expect("a u64 register");
        let cell = k.output_cell("total").expect("a computed output's cell");
        assert_eq!(cell.snapshot().value, Value::None, "{engine}");
        assert_eq!(k.pull("total"), Value::U64(22), "{engine}");
        assert_eq!(cell.snapshot().value, Value::U64(22), "{engine}");
    }
}

/// A child's input bound to its parent's computed output refuses a
/// write on every engine pair, so no sibling reads a value no pull of
/// the parent produced; a host's publication to the cell is refused
/// too (C3).
#[test]
fn a_child_cannot_write_its_parent_s_output() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(PARENT, parent_engine);
            root.put_coordinates(&[4]);
            assert_eq!(root.pull("total"), Value::U64(24), "{pair}");
            let child = module(root.as_ref(), "op", CHILD);
            let mut a = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut b = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(
                a.set_input("total", Value::U64(99)),
                Err(WriteError::ReadOnly {
                    slot: "total".into()
                }),
                "{pair}"
            );
            assert!(
                matches!(
                    polydat::kernel::Assigner::bind(a.as_mut(), &[], &[], &["total"])
                        .and_then(|mut bound| bound.set_at(0, Value::U64(99))),
                    Err(WriteError::ReadOnly { .. })
                ),
                "{pair}: through a binding"
            );
            b.put_coordinates(&[0]);
            assert_eq!(b.pull("next"), Value::U64(25), "{pair}: the sibling");
            let cell = root.output_cell("total").expect("the cell");
            assert_eq!(
                cell.publish("total", Value::U64(99)),
                Err(WriteError::ReadOnly {
                    slot: "total".into()
                }),
                "{pair}: a host"
            );
            assert_eq!(cell.snapshot().value, Value::U64(24), "{pair}");
        }
    }
}

/// Whether a slot writes its cell is decided when the cell is bound and
/// travels with the binding: a fork of a child bound to its parent's
/// output refuses a write as the child does, a value of the wrong type
/// included (the read-only refusal precedes the type's), and a fork of
/// a child bound to its parent's `shared` register writes it through,
/// on every engine pair (cross_fiber_invalidation.md §4.1).
#[test]
fn a_fork_keeps_what_its_slots_may_write() {
    let parent_src = "input cycle: u64\nshared reg := 3\ntotal := u64_add(cycle, 20)\n";
    let child_src =
        "input cycle: u64\nextern total: u64\nextern reg: u64\nnext := u64_add(total, reg)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(parent_src, parent_engine);
            root.init().unwrap_or_else(|e| panic!("{pair}: {e}"));
            root.put_coordinates(&[4]);
            assert_eq!(root.pull("total"), Value::U64(24), "{pair}");
            let child = module(root.as_ref(), "op", child_src);
            let bound = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut fork = bound.fork();
            for value in [Value::U64(99), Value::Str("no".into())] {
                assert_eq!(
                    fork.set_input("total", value.clone()),
                    Err(WriteError::ReadOnly {
                        slot: "total".into()
                    }),
                    "{pair}: the fork, {value:?}"
                );
            }
            assert_eq!(
                fork.set_input("reg", Value::Str("no".into())),
                Err(WriteError::TypeMismatch {
                    slot: "reg".into(),
                    expected: PortType::U64,
                    got: PortType::Str,
                }),
                "{pair}: the register judges the value"
            );
            fork.set_input("reg", Value::U64(7))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(root.pull("reg"), Value::U64(7), "{pair}: written through");
            fork.put_coordinates(&[4]);
            assert_eq!(fork.pull("next"), Value::U64(31), "{pair}");
        }
    }
}

/// A child declaring a `const` of the name of its parent's computed
/// output owns the name: it binds and initializes, reads its own value,
/// and leaves the parent's cell as the parent's pulls leave it.
#[test]
fn a_child_s_const_owns_the_name_of_its_parent_s_output() {
    let child_src = "input cycle: u64\nconst total := 5\nnext := u64_add(total, 1)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(PARENT, parent_engine);
            root.put_coordinates(&[1]);
            assert_eq!(root.pull("total"), Value::U64(21), "{pair}");
            let mut kid = module(root.as_ref(), "op", child_src)
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            kid.put_coordinates(&[0]);
            assert_eq!(kid.pull("next"), Value::U64(6), "{pair}");
            root.put_coordinates(&[2]);
            assert_eq!(root.pull("total"), Value::U64(22), "{pair}");
            assert_eq!(kid.pull("next"), Value::U64(6), "{pair}: still its own");
        }
    }
}

/// A child declaring a `shared` register of the name of its parent's
/// computed output binds the parent's cell, and its initialization does
/// not seed it: the parent's cell holds `None` until the parent pulls
/// (C3).
#[test]
fn a_child_s_init_does_not_seed_its_parent_s_output() {
    let child_src = "extern n: u64 = 3\nshared total := hash(n)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let root = compile(PARENT, parent_engine);
            let child = module(root.as_ref(), "op", child_src);
            let _kid = child
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let cell = root.output_cell("total").expect("the cell");
            assert_eq!(cell.snapshot().value, Value::None, "{pair}: not seeded");
        }
    }
}

/// A child whose input is bound to its parent's computed output does not
/// offer that cell to a module built under it as a register to write
/// through (C3).
#[test]
fn a_parent_s_output_is_no_write_through_target_below_its_child() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let root = compile(PARENT, parent_engine);
            let kid = module(root.as_ref(), "op", CHILD)
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert!(
                kid.cells_in_scope()
                    .iter()
                    .any(|e| e.name == "total" && e.cell.role() == CellRole::Broadcast),
                "{pair}: carried, as read-only"
            );
            assert!(
                ParentView::of_kernel(kid.as_ref())
                    .shared_cells()
                    .iter()
                    .all(|c| c.name != "total"),
                "{pair}: not a register a grandchild writes through"
            );
        }
    }
}

/// A cell a host made keeps its value through the initialization of a
/// kernel it is attached to, on every engine (C4).
#[test]
fn a_host_cell_keeps_its_value_through_init() {
    let src = "extern n: u64 = 3\nshared counter := hash(n)\n";
    for engine in engines() {
        let program = compile(src, engine).into_program();
        let mut k = program.create_uninitialized();
        let host = SharedCell::new("counter", PortType::U64, Value::U64(7)).expect("a u64 cell");
        k.attach_shared_cell("counter", host.clone())
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.init().unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(
            (host.snapshot().value, host.snapshot().revision),
            (Value::U64(7), 0),
            "{engine}: untouched"
        );
        assert_eq!(k.pull("counter"), Value::U64(7), "{engine}");
    }
}

/// Kernels sharing one unseeded register and initializing on different
/// threads at once seed it once (C4).
#[test]
fn kernels_initializing_over_one_register_seed_it_once() {
    let src = "extern n: u64 = 3\nshared counter := hash(n)\n";
    for engine in engines() {
        let program = compile(src, engine).into_program();
        for round in 0..24 {
            let first = program.clone().create_uninitialized();
            let cell = first.shared_cells()[0].cell.clone();
            assert!(!cell.is_seeded(), "{engine}: a kernel's own, unseeded");
            let mut kernels = vec![first];
            for _ in 0..3 {
                let mut k = program.clone().create_uninitialized();
                k.attach_shared_cell("counter", cell.clone())
                    .unwrap_or_else(|e| panic!("{engine}: {e}"));
                kernels.push(k);
            }
            let barrier = Arc::new(Barrier::new(kernels.len()));
            let handles: Vec<_> = kernels
                .into_iter()
                .map(|mut k| {
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        barrier.wait();
                        k.init().expect("initializes");
                        k.pull("counter")
                    })
                })
                .collect();
            let seeded = cell.snapshot().value;
            for h in handles {
                let value = h.join().expect("no panic");
                assert_ne!(value, Value::None, "{engine}");
            }
            assert_eq!(cell.revision(), 1, "{engine}, round {round}: seeded once");
            let _ = seeded;
        }
    }
}

/// A coordinate is never bound to a cell, whatever the name of a cell
/// in its parent's scope: the child positions it with `put_coordinates`, on
/// every engine pair (C5).
#[test]
fn a_coordinate_is_never_bound_to_a_parent_s_cell() {
    let parent_src = "input cycle: u64\nshared step := 0\nseen := u64_add(step, 0)\n";
    let child_src = "input step: u64\nout := u64_add(step, 1)\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let root = compile(parent_src, parent_engine);
            let mut kid = module(root.as_ref(), "op", child_src)
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            kid.put_coordinates(&[5]);
            assert_eq!(kid.pull("out"), Value::U64(6), "{pair}");
            assert_eq!(
                kid.bind_input_cell("step", root.shared_cells()[0].cell.clone()),
                Ok(false),
                "{pair}: a coordinate takes no cell"
            );
        }
    }
}

/// A host attaches a cell only to a `shared` binding, on every engine: a
/// plain extern a binder bound to a parent's cell is refused, and a
/// kernel created from such a child's program has its own register for
/// it again (C6).
#[test]
fn a_host_attaches_only_to_a_shared_binding() {
    let parent_src = "input cycle: u64\nshared total := 0\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let root = compile(parent_src, parent_engine);
            let mut kid = module(root.as_ref(), "op", CHILD)
                .instantiate_under(root.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert!(kid.shared_cells().is_empty(), "{pair}: no `shared` binding");
            let host = SharedCell::new("total", PortType::U64, Value::U64(7)).unwrap();
            assert_eq!(
                kid.attach_shared_cell("total", host),
                Err(SharedCellError::NotACell {
                    name: "total".into()
                }),
                "{pair}"
            );
            let mut fresh = kid.into_program().create_kernel();
            assert!(fresh.shared_cells().is_empty(), "{pair}");
            assert!(
                fresh.cells_in_scope().iter().all(|e| e.name != "total"),
                "{pair}: the created kernel holds no parent's cell"
            );
            fresh.set_input("total", Value::U64(5)).expect("its own");
            fresh.put_coordinates(&[0]);
            assert_eq!(fresh.pull("next"), Value::U64(6), "{pair}");
            assert_eq!(
                root.shared_cells()[0].cell.snapshot().value,
                Value::U64(0),
                "{pair}: the parent's register is untouched"
            );
        }
    }
}

/// A broadcast cell is no register a host joins a `shared` binding to.
#[test]
fn a_broadcast_cell_is_not_attached_as_a_register() {
    let src = "input cycle: u64\nshared total := 0\nseen := u64_add(total, 0)\n";
    for engine in engines() {
        let root = compile(PARENT, engine);
        let cell = root.output_cell("total").expect("the cell");
        let mut k = compile(src, engine);
        assert_eq!(
            k.attach_shared_cell("total", cell),
            Err(SharedCellError::Broadcast {
                name: "total".into()
            }),
            "{engine}"
        );
    }
}

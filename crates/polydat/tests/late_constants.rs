// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Constants fixed when the kernel is initialized (polydat_grammar.md
//! §8, engines.md §3.7). A node's state constant takes a value fixed for
//! the kernel's life that arrives only at initialization — a `const`
//! over an `extern`, a `for` body's tuple value, a tile projection's
//! element — without changing the program: one program image serves
//! every value, each kernel holds the node's state for its own value,
//! and native code reads it from a slot. A value the node refuses fails
//! initialization; a value that changes per cycle is still refused when
//! the program is built, and so is a late value for a build-only
//! constant.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::{Kernel, KernelProgram};
use polydat::{Engine, KernelError};

/// Every engine in every provenance mode it builds, pure native
/// included where the build has it.
fn every_engine() -> Vec<Engine> {
    use polydat::{JitMode, Provenance};
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(
        [
            Provenance::Raw,
            Provenance::Push,
            Provenance::Pull,
            Provenance::PushPull,
        ]
        .iter()
        .map(|&p| Engine::Closures(p)),
    );
    if cfg!(feature = "jit") {
        // Native has no push-only kernel (engines.md §4).
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

const EXTERN_LENGTH: &str = "input cycle: u64\nextern length: u64 = 1000\nconst n := length\nlfsr := shuffle(cycle, size: n)\n";

fn literal(size: u64) -> String {
    format!("input cycle: u64\nlfsr := shuffle(cycle, size: {size})\n")
}

fn options(engine: Engine) -> CompileOptions {
    CompileOptions::default().engine(engine)
}

fn build(source: &str, options: &CompileOptions) -> Box<dyn Kernel> {
    compile(source, options).unwrap_or_else(|e| panic!("{e}\n{source}"))
}

/// `output` at each of `cycles` on `kernel`.
fn trace(kernel: &mut dyn Kernel, output: &str, cycles: std::ops::Range<u64>) -> Vec<Value> {
    cycles
        .map(|c| {
            kernel.put_coordinates(&[c]);
            kernel.pull(output)
        })
        .collect()
}

/// A kernel of `program` with `length` set before it is initialized.
fn with_length(program: &std::sync::Arc<dyn KernelProgram>, length: u64) -> Box<dyn Kernel> {
    let mut kernel = program.clone().create_uninitialized();
    kernel
        .set_input("length", Value::U64(length))
        .expect("length is an extern");
    kernel.init().expect("initializes");
    kernel
}

/// The reported case: a `const` over an `extern` builds, answers as the
/// literal of the extern's default, and, with the extern set before the
/// kernel is initialized, as the literal of that value: a permutation of
/// its range, on every engine, from one program.
#[test]
fn a_const_over_an_extern_is_a_state_constant_set_at_initialization() {
    for engine in every_engine() {
        let options = options(engine);
        let mut kernel = build(EXTERN_LENGTH, &options);
        let mut thousand = build(&literal(1000), &options);
        assert_eq!(
            trace(kernel.as_mut(), "lfsr", 0..256),
            trace(thousand.as_mut(), "lfsr", 0..256),
            "{engine}: the default, 1000"
        );
        let program = kernel.into_program();
        let ledger = program.ledger().clone();
        let before = ledger.programs();
        let mut wide = with_length(&program, 4096);
        let mut four_k = build(&literal(4096), &options);
        let got = trace(wide.as_mut(), "lfsr", 0..4096);
        assert_eq!(got, trace(four_k.as_mut(), "lfsr", 0..4096), "{engine}");
        let mut seen: Vec<u64> = got.iter().map(Value::as_u64).collect();
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..4096).collect::<Vec<_>>(),
            "{engine}: a permutation"
        );
        // Initialization compiled nothing: the kernel runs the program.
        assert_eq!(ledger.programs(), before, "{engine}: nothing built");
        assert_eq!(wide.program_id(), program.program_id(), "{engine}");
    }
}

/// A kernel initialized again after its extern changed runs with the
/// state for the new value.
#[test]
fn initializing_again_after_the_extern_changes_sets_the_new_state() {
    for engine in every_engine() {
        let options = options(engine);
        let mut kernel = build(EXTERN_LENGTH, &options);
        kernel.set_input("length", Value::U64(4096)).unwrap();
        kernel.init().expect("initializes again");
        let mut four_k = build(&literal(4096), &options);
        assert_eq!(
            trace(kernel.as_mut(), "lfsr", 0..512),
            trace(four_k.as_mut(), "lfsr", 0..512),
            "{engine}"
        );
    }
}

/// A kernel's initialization relinks it to the node built for its value
/// (engines.md §3.7), and what it relinked holds through the kernel's
/// life on every engine and in every provenance mode: initialized again
/// with each of several values, it answers as each value's literal; a
/// fork answers as its kernel did after the kernel is dropped, and goes
/// on doing so after `reset_inputs`, which leaves a const as it is, until
/// it is initialized again, when it takes the reset extern's default; and
/// a kernel created from the program runs the program's node for its own
/// value, whatever the kernels before it were relinked to. The nodes are
/// a `u64` op (`shuffle`), a slot kit with scratch (`dist_zipf`), a native
/// cone on the interpreter (`clamp_f64` over `to_f64`) and a list
/// (`mixed_radix`).
#[test]
fn a_relinked_kernel_holds_its_node_through_reinit_forks_and_reset() {
    type Literal = fn(u64) -> String;
    type Written = fn(u64) -> Value;
    let radixes = |n: u64| Value::VecU64(polydat::ast::SliceArc::from_vec(vec![7, n]));
    let cases: [(&str, Literal, &str, Written, [u64; 3]); 4] = [
        (
            EXTERN_LENGTH,
            literal,
            "length",
            Value::U64,
            [1000, 4096, 17],
        ),
        (
            "input cycle: u64\nextern length: u64 = 1000\nconst n := length\n\
             lfsr := dist_zipf(unit_interval(hash(cycle)), n, 1.1)\n",
            |n| {
                format!(
                    "input cycle: u64\nlfsr := dist_zipf(unit_interval(hash(cycle)), {n}, 1.1)\n"
                )
            },
            "length",
            Value::U64,
            [1000, 4096, 17],
        ),
        (
            "input cycle: u64\nextern top: f64 = 1000.0\nconst t := top\n\
             lfsr := clamp_f64(to_f64(cycle * 7), 0.0, t)\n",
            |n| format!("input cycle: u64\nlfsr := clamp_f64(to_f64(cycle * 7), 0.0, {n}.0)\n"),
            "top",
            |n| Value::F64(n as f64),
            [1000, 300, 17],
        ),
        (
            "input cycle: u64\nextern v: vec_u64 = [7, 1000]\nconst l := v\n\
             (a, b) := mixed_radix(cycle, l)\nlfsr := a * 100000 + b\n",
            |n| {
                format!(
                    "input cycle: u64\n(a, b) := mixed_radix(cycle, 7, {n})\n\
                     lfsr := a * 100000 + b\n"
                )
            },
            "v",
            radixes,
            [1000, 0, 17],
        ),
    ];
    for (source, literal, name, written, [default, first, second]) in cases {
        for engine in every_engine() {
            let options = options(engine);
            let want = |n: u64| {
                let mut kernel = build(&literal(n), &options);
                trace(kernel.as_mut(), "lfsr", 0..200)
            };
            let program = build(source, &options).into_program();
            let mut kernel = program.clone().create_uninitialized();
            kernel.set_input(name, written(first)).expect("an extern");
            kernel.init().expect("initializes");
            assert_eq!(
                trace(kernel.as_mut(), "lfsr", 0..200),
                want(first),
                "{engine}: {first}\n{source}"
            );
            kernel.set_input(name, written(second)).unwrap();
            kernel.init().expect("initializes again");
            assert_eq!(
                trace(kernel.as_mut(), "lfsr", 0..200),
                want(second),
                "{engine}: initialized again with {second}\n{source}"
            );
            let mut fork = kernel.fork();
            drop(kernel);
            assert_eq!(
                trace(fork.as_mut(), "lfsr", 0..200),
                want(second),
                "{engine}: the fork, its kernel dropped\n{source}"
            );
            fork.reset_inputs();
            assert_eq!(
                trace(fork.as_mut(), "lfsr", 0..200),
                want(second),
                "{engine}: the fork after reset_inputs, the const as it was\n{source}"
            );
            fork.init().expect("initializes again");
            assert_eq!(
                trace(fork.as_mut(), "lfsr", 0..200),
                want(default),
                "{engine}: the fork, reset and initialized: the default\n{source}"
            );
            let mut created = program.clone().create_uninitialized();
            created.init().expect("initializes");
            assert_eq!(
                trace(created.as_mut(), "lfsr", 0..200),
                want(default),
                "{engine}: a kernel created from the program\n{source}"
            );
        }
    }
}

/// A value the node refuses fails initialization with the refusal the
/// literal meets when the program is built, naming the node, the
/// parameter and the value.
#[test]
fn a_refused_value_fails_initialization_in_the_literals_words() {
    for engine in every_engine() {
        let program = build(EXTERN_LENGTH, &options(engine)).into_program();
        let mut kernel = program.create_uninitialized();
        kernel.set_input("length", Value::U64(0)).unwrap();
        match kernel.init() {
            Err(KernelError::InitConstant {
                node,
                parameter,
                value,
                reason,
            }) => {
                assert_eq!(node, "shuffle", "{engine}");
                assert_eq!(parameter, "size", "{engine}");
                assert_eq!(value, "0", "{engine}");
                assert!(
                    reason.starts_with("size must be at least 1"),
                    "{engine}: {reason}"
                );
            }
            other => panic!("{engine}: {other:?}"),
        }
        // A default the node refuses fails the build, which initializes.
        let zero = EXTERN_LENGTH.replace("= 1000", "= 0");
        let err = compile(&zero, &options(engine)).err().expect("refused");
        assert!(
            err.to_string()
                .contains("bad constant shuffle: size must be at least 1"),
            "{engine}: {err}"
        );
        assert!(
            err.to_string()
                .contains("size took 0 when the kernel was initialized"),
            "{engine}: {err}"
        );
    }
}

/// A value that changes while the kernel lives is still refused when
/// the program is built, naming the lifecycle.
#[test]
fn a_per_cycle_value_is_refused_at_build_naming_its_lifecycle() {
    for engine in every_engine() {
        for (source, want) in [
            (
                "input cycle: u64\nlfsr := shuffle(cycle, size: cycle)\n",
                "shuffle: size takes a value fixed for the kernel's life; `cycle` reads the \
                 input `cycle`, which changes every cycle",
            ),
            (
                "input cycle: u64\nextern length: u64 = 8\nlfsr := shuffle(cycle, size: length)\n",
                "`length` reads the extern `length`, which a host may set at any time",
            ),
            (
                "input cycle: u64\nm := cycle + 1\nlfsr := shuffle(cycle, size: m)\n",
                "`m` reads `m`, which is not a const",
            ),
        ] {
            let err = compile(source, &options(engine)).err().expect("refused");
            assert!(err.to_string().contains(want), "{engine}: {err}");
        }
    }
}

/// A partial application fills a node's state constant with a value
/// fixed at initialization, as a call does: passed to a module's
/// function parameter, and as a fold's map, which runs in a body
/// program of its own, it answers what the call with the extern's value
/// as a literal answers. A per-cycle value in it is still refused at
/// build, naming its lifecycle.
#[test]
fn a_partial_application_takes_a_value_fixed_at_initialization() {
    let late = "input cycle: u64\nextern length: u64 = 1000\nconst n := length\n\
                apply(f: fn(u64) -> u64, x: u64) -> (y: u64) := { y := f(x) }\n\
                y := apply(shuffle(_, size: n), cycle)\n\
                s := fold(for i in 0..{n}, u64_add(_, _), 0, map: apply(shuffle(_, size: n), _))\n";
    let fixed = |size: u64| {
        format!(
            "input cycle: u64\ny := shuffle(cycle, size: {size})\n\
             s := fold(for i in 0..{size}, u64_add(_, _), 0, map: shuffle(_, size: {size}))\n"
        )
    };
    for engine in every_engine() {
        let options = options(engine);
        let program = build(late, &options).into_program();
        for size in [1000u64, 4096] {
            let mut kernel = with_length(&program, size);
            let mut literal = build(&fixed(size), &options);
            assert_eq!(
                trace(kernel.as_mut(), "y", 0..size),
                trace(literal.as_mut(), "y", 0..size),
                "{engine}: {size}"
            );
            // The sum of a permutation of [0, size).
            let sum = Value::U64(size * (size - 1) / 2);
            assert_eq!(trace(kernel.as_mut(), "s", 0..1), vec![sum.clone()]);
            assert_eq!(trace(literal.as_mut(), "s", 0..1), vec![sum], "{engine}");
        }
        let per_cycle = "input cycle: u64\n\
                         apply(f: fn(u64) -> u64, x: u64) -> (y: u64) := { y := f(x) }\n\
                         y := apply(shuffle(_, size: cycle), cycle)\n";
        let err = compile(per_cycle, &options).err().expect("refused");
        assert_eq!(
            err.to_string(),
            "line 3, col 29: shuffle: size takes a value fixed for the kernel's life; `cycle` \
             reads the input `cycle`, which changes every cycle",
            "{engine}"
        );
    }
}

/// Every build-only constant of the library refuses a value fixed only
/// at initialization, saying why it has to be known when the program is
/// built.
#[test]
fn a_build_only_constant_refuses_a_late_value() {
    // Each node of the repository with a build-only constant, found by
    // its declaration, is refused with the reason it declares.
    let mut refused = Vec::new();
    for sig in polydat::dsl::registry::registry() {
        for p in sig.params {
            let polydat::dsl::registry::ConstKind::Build(why) = p.const_kind else {
                continue;
            };
            let ty = match p.slot_type {
                polydat::ast::SlotType::ConstStr => ("str", format!("{:?}", p.example)),
                polydat::ast::SlotType::ConstU64 => ("u64", "1".to_string()),
                polydat::ast::SlotType::ConstF64 => ("f64", "1.0".to_string()),
                _ => continue,
            };
            let source = format!(
                "input cycle: u64\nextern e: {} = {}\nconst c := e\no := {}({}: c)\n",
                ty.0, ty.1, sig.name, p.name
            );
            let err = compile(&source, &CompileOptions::default())
                .err()
                .unwrap_or_else(|| panic!("{}: {} took a late value\n{source}", sig.name, p.name));
            let text = err.to_string();
            assert!(
                text.contains("takes a value known when the program is built")
                    && text.contains(why),
                "{}.{}: {text}",
                sig.name,
                p.name
            );
            refused.push(format!("{}.{}", sig.name, p.name));
        }
    }
    assert!(
        refused.contains(&"tile_render.program".to_string()),
        "{refused:?}"
    );
}

/// A kernel of `source` with the extern `name` set to `value` before it
/// is initialized: what initialization makes of it.
fn initialized_with(
    source: &str,
    options: &CompileOptions,
    name: &str,
    value: Value,
) -> Result<Box<dyn Kernel>, KernelError> {
    let program = build(source, options).into_program();
    let mut kernel = program.create_uninitialized();
    kernel.set_input(name, value).expect("an extern");
    kernel.init().map(|()| kernel)
}

/// A list parameter takes a list fixed at initialization: its elements
/// are the node's trailing constants, and each kernel's list takes the
/// place of the one the program was typed with, whatever its length.
/// `mixed_radix`'s radixes, `assert_one_of`'s allowed values and
/// `reg_shuffle_bytes`'s mask (which native code reads from two slots
/// into a `swizzle`) each give what the literal list gives, on every
/// engine and in every provenance mode.
#[test]
fn a_list_parameter_takes_a_list_fixed_at_initialization() {
    let mask: Vec<u64> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];
    let shown = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
    let cases: Vec<(String, &str, Vec<u64>, String, &str)> = vec![
        (
            "input cycle: u64\nextern v: vec_u64 = [2, 3]\nconst l := v\n\
             (a, b) := mixed_radix(cycle, l)\no := a * 100 + b\n"
                .to_string(),
            "v",
            vec![7, 0],
            "input cycle: u64\n(a, b) := mixed_radix(cycle, 7, 0)\no := a * 100 + b\n".to_string(),
            "o",
        ),
        (
            "input cycle: u64\nextern v: vec_u64 = [0, 1, 2]\nconst l := v\n\
             o := assert_one_of(cycle % 5, l)\n"
                .to_string(),
            "v",
            vec![4, 3, 2, 1, 0],
            "input cycle: u64\no := assert_one_of(cycle % 5, [4, 3, 2, 1, 0])\n".to_string(),
            "o",
        ),
        (
            format!(
                "input cycle: u64\nextern v: vec_u64 = [{}]\nconst m := v\n\
                 o := reg_lane_i64(reg_shuffle_bytes(reg_splat_i64(hash(cycle)), m), 0)\n",
                shown(&(0..16).rev().collect::<Vec<u64>>())
            ),
            "v",
            mask.clone(),
            format!(
                "input cycle: u64\n\
                 o := reg_lane_i64(reg_shuffle_bytes(reg_splat_i64(hash(cycle)), {}), 0)\n",
                shown(&mask)
            ),
            "o",
        ),
    ];
    for (source, name, value, literal, output) in &cases {
        for engine in every_engine() {
            let options = options(engine);
            let mut want = build(literal, &options);
            let want = trace(want.as_mut(), output, 0..40);
            let mut kernel = initialized_with(
                source,
                &options,
                name,
                Value::VecU64(polydat::ast::SliceArc::from_vec(value.clone())),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
            assert_eq!(
                trace(kernel.as_mut(), output, 0..40),
                want,
                "{engine}\n{source}"
            );
        }
    }
}

/// A late list the node refuses fails initialization in the literal's
/// words, and so does one that gives the node another shape than the
/// program was built for: `mixed_radix` with three radixes where the
/// program destructures two digits.
#[test]
fn a_late_list_the_node_or_the_program_cannot_take_fails_initialization() {
    let radixes = "input cycle: u64\nextern v: vec_u64 = [2, 3]\nconst l := v\n\
                   (a, b) := mixed_radix(cycle, l)\n";
    let mask = "input cycle: u64\nextern v: vec_u64 = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, \
                3, 2, 1, 0]\nconst m := v\no := reg_shuffle_bytes(reg_splat_i64(cycle), m)\n";
    for engine in every_engine() {
        let options = options(engine);
        let refused = |source: &str, value: Vec<u64>| match initialized_with(
            source,
            &options,
            "v",
            Value::VecU64(polydat::ast::SliceArc::from_vec(value)),
        ) {
            Err(KernelError::InitConstant { reason, .. }) => reason,
            Err(other) => panic!("{engine}: {other}"),
            Ok(_) => panic!("{engine}: took the list\n{source}"),
        };
        assert_eq!(
            refused(radixes, vec![0, 2]),
            "radix 0 must be non-zero",
            "{engine}"
        );
        assert_eq!(
            refused(radixes, vec![2, 3, 4]),
            "gives the node 3 output(s) (u64, u64, u64), and the program was built for 2 \
             (u64, u64): the value has to keep the shape the program's own value gives it",
            "{engine}"
        );
        assert_eq!(
            refused(mask, vec![0; 15]),
            "mask must have exactly 16 entries, got 15",
            "{engine}"
        );
        assert_eq!(
            refused(mask, [vec![16], vec![0; 15]].concat()),
            "mask[0] = 16 out of range 0..16",
            "{engine}"
        );
    }
}

/// A `for` body whose constant parameter reads its tuple value builds,
/// each activation over its own range, from one body program per
/// engine: the activations compile nothing.
#[test]
fn a_for_body_runs_every_tuple_value_on_one_program() {
    let source =
        "input cycle: u64\nfor len in 1024, 4096, 1024 {\n    x := shuffle(cycle, size: len)\n}\n";
    for engine in every_engine() {
        let options = options(engine);
        let mut root = build(source, &options);
        let ledger = root.ledger().clone();
        let mut stream = root.traverse(0).expect("opens");
        let body = stream.body_program().expect("the body's program");
        let before = ledger.programs();
        for (index, size) in [1024u64, 4096, 1024].into_iter().enumerate() {
            let mut act = stream.activation(index).expect("activates");
            assert_eq!(act.kernel.program_id(), body.program_id(), "{engine}");
            let mut want = build(&literal(size), &options);
            let wanted = trace(want.as_mut(), "lfsr", 0..256);
            // Two literal builds for the check, and none for the body.
            assert_eq!(
                trace(act.kernel.as_mut(), "x", 0..256),
                wanted,
                "{engine}: activation {index}"
            );
        }
        assert_eq!(ledger.programs(), before, "{engine}: no program per value");
        stream = root.traverse(0).expect("opens again");
        while let Some(mut act) = stream.advance().expect("activates") {
            act.kernel.put_coordinates(&[3]);
            let _ = act.kernel.pull("x");
        }
        assert_eq!(ledger.programs(), before, "{engine}");
    }
}

/// A traversal body reads the root's `const` over an extern as the
/// value the const took when the root was initialized, as a value and
/// as a constant parameter, on every engine.
#[test]
fn a_body_reads_the_roots_const_over_an_extern() {
    let source = "input cycle: u64\nextern length: u64 = 1000\nconst n := length\n\
                  const half := n / 2\nfor len in 16, 64 {\n    h := half + len\n    \
                  b := hash_range(cycle, half)\n}\n";
    for engine in every_engine() {
        let program = build(source, &options(engine)).into_program();
        for length in [1000u64, 4096] {
            let mut root = with_length(&program, length);
            let mut want = build(
                &format!("input cycle: u64\nb := hash_range(cycle, {})\n", length / 2),
                &options(engine),
            );
            let stream = root.traverse(0).expect("opens");
            for (index, len) in [16u64, 64].into_iter().enumerate() {
                let mut act = stream.activation(index).expect("activates");
                act.kernel.put_coordinates(&[1]);
                assert_eq!(
                    act.kernel.pull("h"),
                    Value::U64(length / 2 + len),
                    "{engine}: length {length}, len {len}"
                );
                assert_eq!(
                    trace(act.kernel.as_mut(), "b", 0..64),
                    trace(want.as_mut(), "b", 0..64),
                    "{engine}: length {length}, len {len}"
                );
            }
        }
    }
}

/// A tile projection body whose constant parameter reads its element
/// renders each element with the state for it, on every engine.
#[test]
fn a_tile_projection_body_takes_each_elements_state() {
    let source = "input cycle: u64\ntile t : text := \"@for len in [1024, 4096] { ${shuffle(cycle, size: len)} }\"\n";
    for engine in every_engine() {
        let options = options(engine);
        let mut tile = build(source, &options);
        let mut small = build(&literal(1024), &options);
        let mut large = build(&literal(4096), &options);
        for cycle in 0..64 {
            tile.put_coordinates(&[cycle]);
            small.put_coordinates(&[cycle]);
            large.put_coordinates(&[cycle]);
            let want = format!(
                "{}{}",
                small.pull("lfsr").as_u64(),
                large.pull("lfsr").as_u64()
            );
            assert_eq!(
                tile.pull("t"),
                Value::Str(want.into()),
                "{engine} at {cycle}"
            );
        }
    }
}

/// A child bound under a parent takes the parent's value into the
/// extern its const reads, and its state is set for it when the binder
/// initializes it, on every engine.
#[test]
fn a_child_bound_under_a_parent_takes_the_parents_value() {
    for engine in every_engine() {
        let options = options(engine);
        let parent = build(
            "input cycle: u64\nextern length: u64 = 4096\nshown := length\n",
            &options,
        );
        let child = build(EXTERN_LENGTH, &options).into_program();
        let mut bound = polydat::kernel::bind_under(parent.as_ref(), child, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut four_k = build(&literal(4096), &options);
        assert_eq!(
            trace(bound.as_mut(), "lfsr", 0..256),
            trace(four_k.as_mut(), "lfsr", 0..256),
            "{engine}"
        );
    }
}

/// A late constant takes the value its const holds, from the const's one
/// evaluation at initialization: a const that reads a nondeterministic
/// node gives the node the reading the const took, not a reading of its
/// own, on every engine, and initializing again gives both the next
/// reading.
#[test]
fn a_late_constant_takes_the_reading_its_nondeterministic_const_took() {
    let source = "input cycle: u64\nextern e: u64 = 0\n\
                  const n := e + random_range(1, 1000000000)\n\
                  x := const_u64(n)\nk := n\n";
    for engine in every_engine() {
        let mut kernel = build(source, &options(engine));
        for round in 0..3 {
            if round > 0 {
                kernel.init().expect("initializes again");
            }
            kernel.put_coordinates(&[round]);
            assert_eq!(
                kernel.pull("x"),
                kernel.pull("k"),
                "{engine}: round {round}"
            );
        }
    }
}

/// A const whose expression gives `None` falls back to the enclosing
/// scope's value of its name (none_semantics.md, "Conditional-shadow
/// semantics for `const`"), and a late constant over it takes that
/// value, as every other reader of the const does, on every engine
/// that carries a `None`.
#[test]
fn a_late_constant_over_a_none_const_takes_the_enclosing_scopes_value() {
    // Alone, the child's `n` is 4096; under the parent, `gate` is 0, the
    // quotient has no value, and `n` is the parent's 1024.
    let parent_src = "input cycle: u64\nconst gate := 0\nconst n := 1024\n";
    let child_src = "input cycle: u64\nextern gate: u64 = 1\nconst n := 4096 / gate\n\
                     lfsr := shuffle(cycle, size: n)\nshown := n\n";
    for engine in every_engine() {
        // Pure native carries no `None`, so a const with none is refused
        // there (engines.md §8).
        if matches!(engine, Engine::PureNative(_)) {
            continue;
        }
        let options = options(engine);
        let parent = build(parent_src, &options);
        let child = build(child_src, &options).into_program();
        let mut bound = polydat::kernel::bind_under(parent.as_ref(), child, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(bound.pull("shown"), Value::U64(1024), "{engine}");
        let mut small = build(&literal(1024), &options);
        assert_eq!(
            trace(bound.as_mut(), "lfsr", 0..256),
            trace(small.as_mut(), "lfsr", 0..256),
            "{engine}"
        );
    }
}

/// The provenance `Auto` selects counts the inputs a per-cycle read can
/// see change (engines.md §5): an extern only its own output reads, an
/// extern only a const's initialization reads, and the slots a late
/// constant's initialization writes leave the choice the literal program
/// gets, so they cost a read nothing.
#[test]
fn inputs_no_read_sees_change_leave_the_selected_provenance_alone() {
    use polydat::Provenance;
    let mut engines = vec![Engine::Closures(Provenance::Auto)];
    if cfg!(feature = "jit") {
        engines.push(Engine::Native(Provenance::Auto));
        engines.push(Engine::PureNative(Provenance::Auto));
    }
    let literal = "input cycle: u64\no := div(cycle, 7)\n";
    let others = [
        "input cycle: u64\nextern x1: u64 = 1\nextern x2: u64 = 2\no := div(cycle, 7)\n",
        "input cycle: u64\nextern e: u64 = 7\nconst k := e\nq := k\no := div(cycle, 7)\n",
        "input cycle: u64\nextern e: u64 = 7\nconst k := e\no := div(cycle, k)\n",
    ];
    for engine in engines {
        let want = build(literal, &options(engine)).engine();
        for source in others {
            assert_eq!(
                build(source, &options(engine)).engine(),
                want,
                "{engine}\n{source}"
            );
        }
        // An extern another node reads still counts.
        let read = "input cycle: u64\nextern x: u64 = 1\no := div(cycle + x, 7)\n";
        assert_ne!(build(read, &options(engine)).engine(), want, "{engine}");
    }
}

/// Each kernel state holds the node it runs for its own values (its
/// binding, engines.md §3.7): a fork runs the node of the kernel it was
/// forked from, and initializing the fork again for another value
/// changes the fork and leaves the original as it was, on every engine:
/// the interpreter, whose node and native cones read the late slots from
/// what initialization bound, the closure tier, whose closure binds the
/// node's own, and native code, which reads the slots.
#[test]
fn a_fork_runs_its_kernels_node_and_initializes_on_its_own() {
    let sources = [
        EXTERN_LENGTH.to_string(),
        // A native cone with the node in it on the interpreter.
        "input cycle: u64\nextern top: f64 = 300.0\nconst t := top\n\
         lfsr := clamp_f64(to_f64(cycle), 0.0, t)\n"
            .to_string(),
        // A node whose closure is a kit with scratch.
        "input cycle: u64\nextern length: u64 = 1000\nconst n := length\n\
         lfsr := dist_zipf(unit_interval(hash(cycle)), n, 1.1)\n"
            .to_string(),
    ];
    for source in &sources {
        let other = source.replace("1000\n", "4096\n").replace("300.0", "17.5");
        for engine in every_engine() {
            let options = options(engine);
            let mut kernel = build(source, &options);
            let mut want = build(source, &options);
            let mut want_other = build(&other, &options);
            let base = trace(want.as_mut(), "lfsr", 0..300);
            assert_eq!(trace(kernel.as_mut(), "lfsr", 0..300), base, "{engine}");
            let mut fork = kernel.fork();
            assert_eq!(
                trace(fork.as_mut(), "lfsr", 0..300),
                base,
                "{engine}: the fork"
            );
            let name = if source.contains("top") {
                "top"
            } else {
                "length"
            };
            let value = if name == "top" {
                Value::F64(17.5)
            } else {
                Value::U64(4096)
            };
            fork.set_input(name, value).unwrap();
            fork.init().expect("initializes again");
            assert_eq!(
                trace(fork.as_mut(), "lfsr", 0..300),
                trace(want_other.as_mut(), "lfsr", 0..300),
                "{engine}: the fork, initialized again\n{source}"
            );
            assert_eq!(
                trace(kernel.as_mut(), "lfsr", 0..300),
                base,
                "{engine}: the original, untouched\n{source}"
            );
        }
    }
}

/// A const evaluated while the kernel initializes can run a late node
/// whose own constant is not set yet: a native cone on the interpreter,
/// a native segment, or pure native code holds the const's nodes beside
/// the late node, and runs every node it holds. The late node runs as
/// its placeholders build it until it is set, so the const takes its own
/// value and the late node's readers take the kernel's, on every engine
/// and in every provenance mode, for a node whose native lowering reads
/// its slots (`clamp_f64`), one that runs its closure from native code
/// (`dist_zipf`). (A late constant cannot read such a const: the const
/// reads a binding that is not one, and a state constant's value is
/// refused at build when it reads one through a const.)
#[test]
fn a_const_evaluated_beside_an_unset_late_node_takes_its_own_value() {
    let cases = [
        (
            "input cycle: u64\nextern top: f64 = 300.0\nextern base: f64 = 2.0\n\
             k := base * 3.0\nconst c := k + 1.0\nconst t := top\n\
             o := clamp_f64(to_f64(cycle) + k, 0.0, t)\n",
            "top",
            Value::F64(17.5),
            "input cycle: u64\nk := 2.0 * 3.0\nc := k + 1.0\n\
             o := clamp_f64(to_f64(cycle) + k, 0.0, 17.5)\n",
        ),
        (
            "input cycle: u64\nextern length: u64 = 1000\nextern base: u64 = 2\n\
             k := base * 3\nconst c := k + 1\nconst n := length\n\
             o := dist_zipf(unit_interval(hash(cycle + k)), n, 1.1)\n",
            "length",
            Value::U64(4096),
            "input cycle: u64\nk := 2 * 3\nc := k + 1\n\
             o := dist_zipf(unit_interval(hash(cycle + k)), 4096, 1.1)\n",
        ),
    ];
    for (source, name, value, literal) in cases {
        for engine in every_engine() {
            let options = options(engine);
            let mut want = build(literal, &options);
            let want_c = want.pull("c");
            let want_o = trace(want.as_mut(), "o", 0..50);
            let program = compile(source, &options)
                .unwrap_or_else(|e| panic!("{engine}: {e}"))
                .into_program();
            let mut kernel = program.create_uninitialized();
            kernel.set_input(name, value.clone()).expect("an extern");
            kernel
                .init()
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
            assert_eq!(kernel.pull("c"), want_c, "{engine}: c\n{source}");
            assert_eq!(
                trace(kernel.as_mut(), "o", 0..50),
                want_o,
                "{engine}: o\n{source}"
            );
            // Built at the defaults: the value the placeholders take,
            // which the provisional node is.
            let mut defaults = build(source, &options);
            assert_eq!(defaults.pull("c"), want_c, "{engine}: c at the defaults");
        }
    }
}

/// On the interpreter, a node whose state constants are fixed at
/// initialization and whose native lowering reads them from slots joins
/// the native cone of its neighbours, as its literal does: the cone
/// reads the slots from words its state's initialization bound.
#[cfg(feature = "jit")]
#[test]
fn a_late_node_joins_a_native_cone_on_the_interpreter() {
    let source = "input cycle: u64\nextern top: f64 = 300.0\nconst t := top\n\
                  o := clamp_f64(to_f64(cycle), 0.0, t)\n";
    let kernel = build(
        source,
        &options(Engine::Interpreter(polydat::JitMode::Auto)),
    );
    let regions = kernel.regions();
    let (_, region) = regions.region_of_output("o").expect("o has a region");
    assert_eq!(region.kind, polydat::RegionKind::NativeSegment);
    assert_eq!(region.nodes.len(), 2, "to_f64 and clamp_f64 in one cone");
}

/// A native cone keeps its slot buffer between evaluations and stores a
/// late node's words into it once per binding: initialized again with
/// another value, a kernel's cone reads the new words, and a fork reads
/// its kernel's, in each cone mode of the interpreter, as the literal
/// of each value does.
#[test]
fn a_cone_reads_the_words_of_its_latest_initialization() {
    let source = "input cycle: u64\nextern top: f64 = 300.0\nextern size: u64 = 300\n\
                  const t := top\nconst n := size\n\
                  o := clamp_f64(to_f64(cycle * 7), 0.0, t)\n\
                  z := dist_zipf(unit_interval(hash(cycle)), n, 1.1)\n";
    let literal = |top: f64| {
        format!(
            "input cycle: u64\no := clamp_f64(to_f64(cycle * 7), 0.0, {top:?})\n\
             z := dist_zipf(unit_interval(hash(cycle)), {}, 1.1)\n",
            top as u64
        )
    };
    for engine in every_engine() {
        let options = options(engine);
        let mut kernel = build(source, &options);
        for top in [300.0, 50.0, 1000.0] {
            kernel.set_input("top", Value::F64(top)).unwrap();
            kernel.set_input("size", Value::U64(top as u64)).unwrap();
            kernel.init().expect("initializes again");
            let mut want = build(&literal(top), &options);
            for output in ["o", "z"] {
                assert_eq!(
                    trace(kernel.as_mut(), output, 0..64),
                    trace(want.as_mut(), output, 0..64),
                    "{engine}: {output}, top {top}"
                );
            }
            let mut fork = kernel.fork();
            assert_eq!(
                trace(fork.as_mut(), "o", 64..128),
                trace(want.as_mut(), "o", 64..128),
                "{engine}: the fork, top {top}"
            );
        }
    }
}

/// A side channel downstream of a late constant sees the node's answer
/// for the value the kernel holds, never one for a stand-in: nothing a
/// late constant feeds is folded or run when the program is built.
#[cfg(feature = "cli")]
#[test]
fn a_side_channel_downstream_of_a_late_constant_sees_only_its_value() {
    let source = "input cycle: u64\nextern length: u64 = 1000\nconst n := length\n\
                  x := shuffle(5, size: n)\ny := inspect(x)\n";
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("late_constants");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("inspect.polydat");
    std::fs::write(&path, source).unwrap();
    let mut want = build(
        "input cycle: u64\nx := shuffle(5, size: 4096)\n",
        &CompileOptions::default(),
    );
    let want = format!("[inspect:inspect] U64({})", want.pull("x").as_u64());
    for engine in ["interpreter", "closures", "native", "pure-native"] {
        if !cfg!(feature = "jit") && engine.contains("native") {
            continue;
        }
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_polydat"))
            .args([
                "run",
                &path.display().to_string(),
                "--cycles",
                "3",
                "--engine",
                engine,
                "--emit-outputs",
                "y",
                "length=4096",
            ])
            .output()
            .expect("polydat runs");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{engine}: {stderr}");
        let lines: Vec<&str> = stderr
            .lines()
            .filter(|l| l.starts_with("[inspect"))
            .collect();
        assert!(!lines.is_empty(), "{engine}: {stderr}");
        assert!(
            lines.iter().all(|l| *l == want),
            "{engine}: {lines:?}, want {want}"
        );
    }
}

/// `length=4096` on the command line changes the permutation's range,
/// as the literal does.
#[cfg(feature = "cli")]
#[test]
fn the_command_line_value_reaches_the_node() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("late_constants");
    std::fs::create_dir_all(&dir).unwrap();
    let run = |name: &str, source: &str, extra: &[&str]| {
        let path = dir.join(name);
        std::fs::write(&path, source).unwrap();
        let mut args = vec![
            "run".to_string(),
            path.display().to_string(),
            "--cycles".into(),
            "64".into(),
            "--emit".into(),
            "jsonl".into(),
            "--emit-outputs".into(),
            "lfsr".into(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_polydat"))
            .args(&args)
            .output()
            .expect("polydat runs");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let assigned = run("extern.polydat", EXTERN_LENGTH, &["length=4096"]);
    let written = run("literal.polydat", &literal(4096), &[]);
    let default = run("extern.polydat", EXTERN_LENGTH, &[]);
    assert_eq!(assigned, written);
    assert_ne!(assigned, default);
}

/// The literal a program writes for `c`.
#[cfg(feature = "jit")]
fn literal_of(c: &polydat::dsl::factory::ConstArg) -> Option<String> {
    use polydat::dsl::factory::ConstArg;
    Some(match c {
        ConstArg::Int(v) => v.to_string(),
        ConstArg::Float(x) if x.is_finite() => format!("{x:?}"),
        ConstArg::Str(s) if !s.contains(['"', '\\', '{']) => format!("\"{s}\""),
        ConstArg::Bool(b) => b.to_string(),
        _ => return None,
    })
}

/// A value of `slot` the parameter's example gives, or one of a few a
/// node commonly takes.
#[cfg(feature = "jit")]
fn candidates(p: &polydat::dsl::registry::ParamSpec) -> Vec<polydat::dsl::factory::ConstArg> {
    use polydat::dsl::factory::ConstArg;
    let mut out = Vec::new();
    if let Ok(v) = p.example.parse::<u64>() {
        out.push(ConstArg::Int(v));
    } else if let Ok(x) = p.example.parse::<f64>() {
        out.push(ConstArg::Float(x));
    } else if let Some(s) = p
        .example
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
    {
        out.push(ConstArg::Str(s.to_string()));
    } else if p.example == "true" || p.example == "false" {
        out.push(ConstArg::Bool(p.example == "true"));
    }
    out.extend([
        ConstArg::Int(3),
        ConstArg::Int(16),
        ConstArg::Int(1),
        ConstArg::Float(0.25),
        ConstArg::Float(2.0),
        ConstArg::Str("a".to_string()),
        ConstArg::Str("1:0.5;2:0.5".to_string()),
        ConstArg::Bool(true),
    ]);
    out.retain(|c| c.fits(p.slot_type));
    out
}

/// For every node of the library whose literal call runs in native code,
/// its native lowering embedding its constants or its kit closing over
/// them, a value fixed only at initialization for each of its state
/// constants builds, answers as the literal does, and stays in native
/// code on native and pure native: no state constant's late value falls
/// out of native code or is refused.
#[cfg(feature = "jit")]
#[test]
fn every_native_lowering_keeps_a_late_state_constant_native() {
    use polydat::ast::{PortType, SlotType};
    use polydat::compile::assembly::WireRef;
    use polydat::dsl::factory::{BuildContext, build_node};
    use polydat::dsl::registry::{Arity, ConstKind};
    use polydat::{Provenance, RegionKind};
    let scalar = |s: SlotType| {
        matches!(
            s,
            SlotType::ConstU64 | SlotType::ConstF64 | SlotType::ConstStr | SlotType::ConstBool
        )
    };
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for sig in polydat::dsl::registry::registry() {
        if !matches!(sig.arity, Arity::Fixed) || sig.params.is_empty() {
            continue;
        }
        if sig
            .params
            .iter()
            .any(|p| p.slot_type.is_const() && !scalar(p.slot_type))
        {
            continue;
        }
        let consts: Vec<_> = sig
            .params
            .iter()
            .filter(|p| p.slot_type.is_const())
            .collect();
        if consts.is_empty() {
            continue;
        }
        // The node's wire types, read from a build with u64 wires.
        let wire_count = sig.params.iter().filter(|p| p.slot_type.is_wire()).count();
        let wires: Vec<WireRef> = (0..wire_count)
            .map(|i| WireRef::input(format!("w{i}")))
            .collect();
        let mut chosen = Vec::new();
        let mut node = None;
        'search: for k in 0..8 {
            chosen = consts
                .iter()
                .map(|p| {
                    let c = candidates(p);
                    c.get(k).or(c.last()).cloned()
                })
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default();
            if chosen.len() != consts.len() {
                break;
            }
            for wire_ty in [PortType::U64, PortType::F64] {
                // A node that reads a resource at construction (a data
                // file) panics on a made-up constant: it is not one
                // this walk can build.
                let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build_node(
                        &BuildContext::default(),
                        sig.name,
                        &wires,
                        &vec![wire_ty; wire_count],
                        &chosen,
                    )
                }));
                if let Ok(Ok(n)) = built {
                    node = Some(n);
                    break 'search;
                }
            }
        }
        let Some(node) = node else { continue };
        let ports: Vec<PortType> = node.meta().wire_inputs().iter().map(|p| p.typ).collect();
        let keyword = |t: PortType| match t {
            PortType::Dyn => PortType::U64.to_keyword(),
            other => other.to_keyword(),
        };
        let default_of = |t: PortType| match t {
            PortType::F64 | PortType::F32 => Some("0.5"),
            PortType::Bool => Some("true"),
            PortType::Str => Some("\"a\""),
            PortType::U64 | PortType::U32 | PortType::U16 | PortType::U8 | PortType::Dyn => {
                Some("7")
            }
            PortType::I64 | PortType::I32 | PortType::I16 | PortType::I8 => Some("7"),
            _ => None,
        };
        let Some(defaults) = ports
            .iter()
            .map(|t| default_of(*t))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let Some(literals) = chosen.iter().map(literal_of).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let source = |late: Option<usize>| -> String {
            let mut text = String::from("input cycle: u64\n");
            let mut args = Vec::new();
            let mut w = 0;
            let mut c = 0;
            for p in sig.params {
                if p.slot_type.is_wire() {
                    let ty = ports.get(w).copied().unwrap_or(PortType::U64);
                    if matches!(ty, PortType::U64 | PortType::Dyn) && w == 0 {
                        args.push(format!("{}: cycle", p.name));
                    } else {
                        text.push_str(&format!("extern w{w}: {} = {}\n", keyword(ty), defaults[w]));
                        args.push(format!("{}: w{w}", p.name));
                    }
                    w += 1;
                } else {
                    if late == Some(c) {
                        let ty = match chosen[c] {
                            polydat::dsl::factory::ConstArg::Int(_) => "u64",
                            polydat::dsl::factory::ConstArg::Float(_) => "f64",
                            polydat::dsl::factory::ConstArg::Bool(_) => "bool",
                            _ => "str",
                        };
                        text.push_str(&format!("extern e: {ty} = {}\nconst k := e\n", literals[c]));
                        args.push(format!("{}: k", p.name));
                    } else {
                        args.push(format!("{}: {}", p.name, literals[c]));
                    }
                    c += 1;
                }
            }
            text.push_str(&format!("o := {}({})\n", sig.name, args.join(", ")));
            text
        };
        let literal_source = source(None);
        for engine in [
            Engine::Native(Provenance::Auto),
            Engine::PureNative(Provenance::Auto),
        ] {
            let Ok(mut lit) = compile(&literal_source, &options(engine)) else {
                continue;
            };
            let native = |k: &dyn Kernel| {
                k.regions()
                    .region_of_output("o")
                    .is_some_and(|(_, r)| r.kind == RegionKind::NativeSegment)
            };
            if !native(lit.as_ref()) {
                continue;
            }
            for (c, p) in consts.iter().enumerate() {
                if matches!(p.const_kind, ConstKind::Build(_)) {
                    continue;
                }
                checked += 1;
                let late_source = source(Some(c));
                let mut late = match compile(&late_source, &options(engine)) {
                    Ok(k) => k,
                    Err(e) => {
                        failures.push(format!("{} {}.{}: refused: {e}", engine, sig.name, p.name));
                        continue;
                    }
                };
                if !native(late.as_ref()) {
                    failures.push(format!(
                        "{} {}.{}: left native code\n{late_source}",
                        engine, sig.name, p.name
                    ));
                }
                // A nondeterministic node answers differently on every
                // build; its placement is what is checked.
                if matches!(node.purity(), polydat::ast::Purity::Nondeterministic { .. }) {
                    continue;
                }
                for cycle in [0u64, 1, 7, 1000] {
                    // A node that refuses the input (an assertion) fails
                    // both reads alike.
                    let read = |k: &mut Box<dyn Kernel>| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            k.put_coordinates(&[cycle]);
                            k.pull("o")
                        }))
                        .ok()
                    };
                    let (a, b) = (read(&mut lit), read(&mut late));
                    if a != b {
                        failures.push(format!(
                            "{} {}.{} at {cycle}: literal {a:?}, late {b:?}",
                            engine, sig.name, p.name
                        ));
                        break;
                    }
                }
            }
        }
    }
    assert!(checked > 20, "only {checked} constants checked");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The region kind that runs the node calling `function` in `kernel`.
fn region_of_call(kernel: &dyn Kernel, function: &str) -> Option<polydat::RegionKind> {
    kernel
        .regions()
        .regions
        .iter()
        .find(|r| r.nodes.iter().any(|n| n.function == function))
        .map(|r| r.kind)
}

/// `stability_profile` with a margin fixed at initialization answers as
/// the literal does on every engine that keeps a `None`, its settled
/// members `None` where no scale is stable, and runs where the literal
/// runs: a node whose kit cannot say `None` for some outputs alone
/// stays out of native code, where its members kit runs
/// (`compiled_slot_members`), rather than joining a native segment
/// whose kit fails on that `None`. Pure native agrees where no member is
/// `None`.
#[test]
fn a_late_stability_profile_answers_a_none_member_where_the_literal_does() {
    let program = |margin: &str, xs: &str| {
        format!(
            "input cycle: u64\nextern xs: vec_f64 = {xs}\nextern mg: f64 = 0.05\nconst m := mg\n\
             w := vec_scale_f64(xs, to_f64(cycle % 3) + 1.0)\n\
             p := stability_profile(w, [4, 8], margin: {margin}, min_samples: 4)\n\
             s := p.settled_scale\nv := p.settled_value\nn := p.n\n"
        )
    };
    let unsettled = "[1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0, 6.0]";
    let settled = "[4.0, 6.0, 8.0, 9.5, 10.0, 10.1, 9.9, 10.0]";
    for xs in [unsettled, settled] {
        let (late, literal) = (program("m", xs), program("0.05", xs));
        for engine in every_engine() {
            if matches!(engine, Engine::PureNative(_)) && xs == unsettled {
                continue;
            }
            let options = options(engine);
            let mut want = build(&literal, &options);
            let mut got = build(&late, &options);
            for output in ["s", "v", "n"] {
                assert_eq!(
                    trace(got.as_mut(), output, 0..6),
                    trace(want.as_mut(), output, 0..6),
                    "{engine}: {output}\n{late}"
                );
            }
            if xs == unsettled {
                assert_eq!(got.pull("s"), Value::None, "{engine}");
            }
            assert_eq!(
                region_of_call(got.as_ref(), "stability_profile"),
                region_of_call(want.as_ref(), "stability_profile"),
                "{engine}: the late node runs where the literal's does"
            );
        }
    }
}

/// A program calling `cycle_walk` over `range` and `seed` in a `fold`
/// body, through a function parameter, and per cycle.
fn cycle_walk_program(head: &str, range: &str, seed: &str) -> String {
    format!(
        "input cycle: u64\n{head}\
         visit(perm: fn(u64) -> u64, i: u64, c: u64) -> (v: u64) := {{\n    v := perm(i * 7 + c)\n}}\n\
         o := fold(for i in 0..64, u64_add(_, _), 0, map: visit(cycle_walk(_, range: {range}, \
         seed: {seed}), _, cycle))\n\
         f := cycle_walk(cycle, range: {range}, seed: {seed})\n"
    )
}

/// `cycle_walk` in a `fold` body over a range and seed fixed at
/// initialization (`permutation_compare`'s `feistel_stats`) answers as
/// the literal does on every engine, for the defaults and for values a
/// host sets, and its native lowering takes the state the node derived
/// from its constants (the half width and the round keys) as its
/// constants, so native code derives nothing per call, for a late value
/// as for a literal one.
#[test]
fn a_late_cycle_walk_in_a_fold_body_answers_as_the_literal() {
    let late = cycle_walk_program(
        "extern length: u64 = 1048576\nextern seed: u64 = 3\nconst n := length\nconst s := seed\n",
        "n",
        "s",
    );
    for engine in every_engine() {
        let options = options(engine);
        let mut want = build(&cycle_walk_program("", "1048576", "3"), &options);
        let mut got = build(&late, &options);
        for output in ["o", "f"] {
            assert_eq!(
                trace(got.as_mut(), output, 0..8),
                trace(want.as_mut(), output, 0..8),
                "{engine}: {output}"
            );
        }
        let program = got.into_program();
        let mut other = program.create_uninitialized();
        other.set_input("length", Value::U64(1000)).unwrap();
        other.set_input("seed", Value::U64(11)).unwrap();
        other.init().expect("initializes");
        let mut thousand = build(&cycle_walk_program("", "1000", "11"), &options);
        for output in ["o", "f"] {
            assert_eq!(
                trace(other.as_mut(), output, 0..8),
                trace(thousand.as_mut(), output, 0..8),
                "{engine}: {output} over 1000, seed 11"
            );
        }
    }
    #[cfg(feature = "jit")]
    {
        use polydat::compile::jit::{JitOp, classify_node};
        use polydat::dsl::factory::{BuildContext, ConstArg, build_node};
        let node = build_node(
            &BuildContext::default(),
            "cycle_walk",
            &[polydat::compile::assembly::WireRef::input("x")],
            &[polydat::ast::PortType::U64],
            &[ConstArg::Int(1000), ConstArg::Int(11), ConstArg::Int(0)],
        )
        .expect("builds");
        let words = node.jit_constants();
        match classify_node(node.as_ref()) {
            JitOp::CycleWalkConst(range, half_bits, keys) => {
                assert_eq!(range, 1000);
                assert_eq!([range, half_bits], [words[0], words[1]]);
                assert_eq!(&keys[..], &words[2..], "the round keys are its constants");
            }
            other => panic!("cycle_walk lowers to {other:?}"),
        }
    }
}

/// `mixed_radix` over a list fixed at initialization runs in native
/// code on native and pure native, each radix read from its slot, and
/// answers as the literal on every engine, a last radix of 0 (the
/// remainder) among them.
#[test]
fn a_late_mixed_radix_list_stays_native_with_a_last_radix_of_zero() {
    let late = "input cycle: u64\nextern v: vec_u64 = [10, 100, 7]\nconst l := v\n\
                (a, b, c) := mixed_radix(cycle, l)\no := a * 1000000 + b * 1000 + c\n";
    for radixes in [vec![3u64, 5, 0], vec![3, 5, 7], vec![10, 100, 7]] {
        let shown = radixes
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let literal = format!(
            "input cycle: u64\n(a, b, c) := mixed_radix(cycle, {shown})\n\
             o := a * 1000000 + b * 1000 + c\n"
        );
        for engine in every_engine() {
            let options = options(engine);
            let mut want = build(&literal, &options);
            let mut got = initialized_with(
                late,
                &options,
                "v",
                Value::VecU64(polydat::ast::SliceArc::from_vec(radixes.clone())),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(
                trace(got.as_mut(), "o", 0..200),
                trace(want.as_mut(), "o", 0..200),
                "{engine}: [{shown}]"
            );
            if matches!(engine, Engine::Native(_) | Engine::PureNative(_)) {
                assert_eq!(
                    region_of_call(got.as_ref(), "mixed_radix"),
                    Some(polydat::RegionKind::NativeSegment),
                    "{engine}: [{shown}]"
                );
            }
        }
    }
}

/// What a run of `kernel` reads of the by-reference externs program
/// below, through every write a host makes: each output at each cycle,
/// after a write of the list, after a fork (whose own writes leave the
/// kernel it came from alone, and which outlives it), and after the
/// externs are put back at their defaults.
fn extern_pair_reads(mut kernel: Box<dyn Kernel>) -> Vec<Value> {
    let list = |v: &[u64]| Value::VecU64(polydat::ast::SliceArc::from_vec(v.to_vec()));
    let read = |k: &mut dyn Kernel, cycles: std::ops::Range<u64>, seen: &mut Vec<Value>| {
        for c in cycles {
            k.put_coordinates(&[c]);
            for name in ["o", "at", "n", "v", "s"] {
                seen.push(k.pull(name));
            }
        }
    };
    let mut seen = Vec::new();
    read(kernel.as_mut(), 0..4, &mut seen);
    kernel.set_input("v", list(&[3, 5, 9, 2])).expect("v");
    read(kernel.as_mut(), 4..8, &mut seen);
    // A read that runs only the late node's cone, then a fork, which
    // takes its own copy of the list and outlives its source.
    kernel.put_coordinates(&[8]);
    seen.push(kernel.pull("o"));
    let mut fork = kernel.fork();
    kernel.set_input("v", list(&[1, 2])).expect("v");
    read(kernel.as_mut(), 9..11, &mut seen);
    drop(kernel);
    read(fork.as_mut(), 9..11, &mut seen);
    fork.set_input("s", Value::Str("written".into()))
        .expect("s");
    read(fork.as_mut(), 11..13, &mut seen);
    fork.reset_inputs();
    read(fork.as_mut(), 13..15, &mut seen);
    seen
}

/// A by-reference extern (a list, a string) reads as the value last
/// written to it on every engine and in every provenance mode: per
/// cycle, after a write that changes its length, in a fork that
/// outlives the kernel it came from, and after the inputs are reset.
/// Pure native code forwards such an extern's pair through its port
/// rather than copying its elements (compiled_handles.md §3), so a
/// program that declares one calls no helper for it, and the list a
/// late `mixed_radix` takes at initialization costs no copy per cycle
/// (engines.md §3.7).
#[test]
fn a_by_reference_extern_reads_as_last_written_on_every_engine() {
    let source = "input cycle: u64\nextern v: vec_u64 = [10, 100, 7]\nextern s: str = \"ab\"\n\
                  const l := v\n(a, b, c) := mixed_radix(cycle, l)\n\
                  n := vec_len(v)\nat := vec_at(v, cycle % n)\n\
                  o := a * 1000000 + b * 1000 + c\n";
    let want = extern_pair_reads(build(
        source,
        &options(Engine::Interpreter(polydat::JitMode::Off)),
    ));
    let mut engines = every_engine();
    if cfg!(feature = "jit") {
        // Both pure native kernels, whichever the selector picks.
        engines.push(Engine::PureNative(polydat::Provenance::Raw));
        engines.push(Engine::PureNative(polydat::Provenance::PushPull));
    }
    for engine in engines {
        let got = extern_pair_reads(build(source, &options(engine)));
        assert_eq!(got, want, "{engine}");
    }
}

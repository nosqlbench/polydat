// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Every engine folds a compile-constant node through its `eval`
//! (engines.md §3.1).
//!
//! A node's compiled form, its `compiled_u64` closure here, is what a
//! compiled engine runs for a step that is not constant. A constant is
//! folded once, at build, by the node's `eval` on every engine, so a
//! node whose compiled form disagrees with its `eval` still folds to
//! the same value everywhere: `eval`'s. The nodes here disagree on
//! purpose. The library catalog requires a node's forms to agree; these
//! hold the fold to `eval` whatever a node does.
//!
//! The nodes register at link time, so this file is a test binary of its
//! own rather than a module of the suite.

use polydat::ast::{CompiledU64Op, NodeMeta, PolydatNode, Port, PortType, Value};
use polydat::compile::assembly::WireRef;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::compile;
use polydat::dsl::factory::{BuildContext, ConstArg};
use polydat::dsl::registry::{FuncCategory, FuncSig, NodeRegistration};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// What every compiled form of these nodes writes, and no `eval` answers.
const DEAD: u64 = 0xDEAD;

/// A `u64` constant whose `eval` answers `answer` and whose compiled
/// form writes [`DEAD`].
struct Disagreeing {
    meta: NodeMeta,
    answer: Value,
}

impl PolydatNode for Disagreeing {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }
    fn eval(&self, _inputs: &[Value], outputs: &mut [Value]) {
        outputs[0] = self.answer.clone();
    }
    fn compiled_u64(&self) -> Option<CompiledU64Op> {
        Some(Box::new(|_inputs, outputs| outputs[0] = DEAD))
    }
}

const fn sig(name: &'static str) -> FuncSig {
    FuncSig::new(name, FuncCategory::Context, &[])
        .with_description("a u64 constant whose compiled form disagrees with its eval")
        .with_output_port(PortType::U64)
}

static SIGS: &[FuncSig] = &[
    sig("host_eval_seven"),
    sig("host_eval_none"),
    sig("host_eval_text"),
];

fn signatures() -> &'static [FuncSig] {
    SIGS
}

fn build(
    _ctx: &BuildContext,
    name: &str,
    _wires: &[WireRef],
    _wire_types: &[PortType],
    _consts: &[ConstArg],
) -> Option<Result<Box<dyn PolydatNode>, String>> {
    let answer = match name {
        "host_eval_seven" => Value::U64(7),
        "host_eval_none" => Value::None,
        // A value its `u64` output does not declare.
        "host_eval_text" => Value::Str("seven".into()),
        _ => return None,
    };
    Some(Ok(Box::new(Disagreeing {
        meta: NodeMeta {
            name: name.into(),
            ins: vec![],
            outs: vec![Port::new("out", PortType::U64)],
        },
        answer,
    })))
}

polydat::inventory::submit! {
    NodeRegistration { signatures, build, validate: None }
}

/// The engines that carry a `None`, in every provenance mode each has.
fn engines_with_none() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Closures(mode));
        // Native has no push-only kernel.
        if mode != Provenance::Push {
            all.push(Engine::Native(mode));
        }
    }
    all
}

/// Pure native in every provenance mode it has, where the build has it.
fn pure_native() -> Vec<Engine> {
    if cfg!(feature = "jit") {
        vec![
            Engine::PureNative(Provenance::Raw),
            Engine::PureNative(Provenance::PushPull),
            Engine::PureNative(Provenance::Auto),
        ]
    } else {
        Vec::new()
    }
}

/// An output and what it holds at a cycle.
type Expected = (&'static str, fn(u64) -> Value);

/// Read every output of `expected` on `k` over a few cycles, by name
/// and by evaluation, and check each is what `eval` gives.
fn assert_reads(k: &mut dyn Kernel, what: &str, expected: &[Expected]) {
    for cycle in 0..3u64 {
        k.put_coordinates(&[cycle]);
        for (name, want) in expected {
            assert_eq!(
                k.pull(name),
                want(cycle),
                "{what}: `{name}` at cycle {cycle}"
            );
        }
        k.eval();
        for (name, want) in expected {
            assert_eq!(
                k.pull(name),
                want(cycle),
                "{what}: `{name}` after eval at cycle {cycle}"
            );
        }
    }
}

/// Read `expected` on the kernel, on a fork of it, after
/// `invalidate_all`, and on two kernels its program creates.
fn assert_every_kernel(mut k: Box<dyn Kernel>, what: &str, expected: &[Expected]) {
    assert_reads(k.as_mut(), what, expected);
    let mut fork = k.fork();
    assert_reads(fork.as_mut(), &format!("{what}, a fork"), expected);
    k.invalidate_all();
    assert_reads(
        k.as_mut(),
        &format!("{what}, after invalidate_all"),
        expected,
    );
    let program = k.into_program();
    for n in 0..2 {
        let mut created = program.clone().create_kernel();
        assert_reads(
            created.as_mut(),
            &format!("{what}, created kernel {n}"),
            expected,
        );
    }
}

/// A constant whose `eval` answers a value: every engine folds it to
/// that value, and a step that reads it per cycle reads it, never the
/// value its compiled form would have written. Pure native, which runs
/// every step as native code, folds it the same way.
#[test]
fn a_constant_folds_to_its_eval_s_value_on_every_engine() {
    let source = "input cycle: u64\na := host_eval_seven()\ns := cycle + a\n";
    let expected: [Expected; 2] = [
        ("a", |_| Value::U64(7)),
        ("s", |cycle| Value::U64(cycle + 7)),
    ];
    for engine in engines_with_none().into_iter().chain(pure_native()) {
        let k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_every_kernel(k, &format!("{engine}"), &expected);
    }
}

/// A constant whose `eval` answers `None`: every engine that carries a
/// `None` folds it to `None`, propagates it by Rule 1, and gives
/// `default_or` its fallback, never reading the bits its compiled form
/// would have written.
#[test]
fn a_constant_folds_to_its_eval_s_none_on_every_engine_that_keeps_one() {
    let source = "input cycle: u64\na := host_eval_seven()\nn := host_eval_none()\n\
                  t := cycle + n\nd := default_or(n, 9)\ndc := default_or(n, cycle)\n\
                  s := cycle + a\n";
    let expected: [Expected; 6] = [
        ("a", |_| Value::U64(7)),
        ("n", |_| Value::None),
        ("t", |_| Value::None),
        ("d", |_| Value::U64(9)),
        ("dc", Value::U64),
        ("s", |cycle| Value::U64(cycle + 7)),
    ];
    for engine in engines_with_none() {
        let k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_every_kernel(k, &format!("{engine}"), &expected);
    }
}

/// Pure native keeps no `None`. A constant whose `eval` answers one is
/// refused at build, naming the node, when a step that runs reads it or
/// the host can read it as an output, as a `None` a kit answers is
/// refused when native code meets it. A call nested in an expression is
/// an output too (`d__anon_0`), so the host can read it.
#[test]
fn pure_native_refuses_a_none_constant_a_run_would_read() {
    for source in [
        "input cycle: u64\nn := host_eval_none()\n",
        "input cycle: u64\nn := host_eval_none()\nt := cycle + n\n",
        "input cycle: u64\nd := default_or(host_eval_none(), 9)\ns := cycle + d\n",
    ] {
        for engine in pure_native() {
            let refused = match compile(source, &CompileOptions::default().engine(engine)) {
                Err(e @ KernelError::Refused { .. }) => e.to_string(),
                Err(e) => panic!("{engine}: refused, not failed: {e}\n{source}"),
                Ok(_) => panic!("{engine}: a None constant a run reads builds\n{source}"),
            };
            assert!(
                refused.contains("host_eval_none") && refused.contains("is None"),
                "{engine}: the refusal names the node: {refused}"
            );
        }
    }
}

/// A constant whose `eval` answers a value its output port does not
/// declare is refused at build, with the same diagnosis, on every
/// engine: the interpreter as well as the compiled ones.
#[test]
fn a_constant_of_another_type_is_refused_on_every_engine() {
    for engine in engines_with_none().into_iter().chain(pure_native()) {
        let src = "input cycle: u64\nc := host_eval_text()\nx := u64_add(c, cycle)\n";
        let err = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains(
                "node 'host_eval_text' answered a str on its output 'out', which declares u64"
            ),
            "{engine}: {err}"
        );
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A constant that is `None` under `pragma strict_values`
//! (graph_compiler.md §2.3, none_semantics.md Rule 1).
//!
//! The strict-wire pass evaluates a source with no wire inputs at build
//! and inserts no `AssertValue` guard when its value is `None`
//! (`ConstraintProof::ConstantNone`), because a node that does not take
//! a `None` is never evaluated on one: it answers `None` itself. These
//! tests hold that to every engine.
//!
//! No node of the library answers `None` with no wire inputs, so the
//! source here is a host node: `host_none_u64()` writes `Value::None`
//! and `host_unwritten_u64()` leaves its output as it found it. Neither
//! has a compiled form, since a closure reads and writes slot bits,
//! which cannot say `None`; the compiled engines refuse them, naming
//! the node, and the interpreter runs them under each cone mode. The
//! library's own way to a `const` that is `None`, a const over an
//! extern with no value, is held to every engine beside them.
//!
//! The node registers at link time, so this file is a test binary of
//! its own rather than a module of the suite.

use polydat::ast::{NodeMeta, PolydatNode, Port, PortType, Value};
use polydat::compile::assembly::WireRef;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::{compile, compile_to_assembler};
use polydat::dsl::events::{CompileEvent, CompileEventLog};
use polydat::dsl::factory::{BuildContext, ConstArg};
use polydat::dsl::registry::{FuncCategory, FuncSig, NodeRegistration};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// A `u64` constant with no value: it writes `Value::None`, or, when
/// `write` is false, writes nothing at all.
struct NoneSource {
    meta: NodeMeta,
    write: bool,
}

impl PolydatNode for NoneSource {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }
    fn eval(&self, _inputs: &[Value], outputs: &mut [Value]) {
        if self.write {
            outputs[0] = Value::None;
        }
    }
}

const fn sig(name: &'static str) -> FuncSig {
    FuncSig::new(name, FuncCategory::Context, &[])
        .with_description("a u64 constant with no value")
        .with_output_port(PortType::U64)
}

static SIGS: &[FuncSig] = &[sig("host_none_u64"), sig("host_unwritten_u64")];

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
    let write = match name {
        "host_none_u64" => true,
        "host_unwritten_u64" => false,
        _ => return None,
    };
    Some(Ok(Box::new(NoneSource {
        meta: NodeMeta {
            name: name.into(),
            ins: vec![],
            outs: vec![Port::new("out", PortType::U64)],
        },
        write,
    })))
}

polydat::inventory::submit! {
    NodeRegistration { signatures, build, validate: None }
}

/// The interpreter under each cone mode.
const INTERPRETERS: [Engine; 3] = [
    Engine::Interpreter(JitMode::Off),
    Engine::Interpreter(JitMode::Auto),
    Engine::Interpreter(JitMode::Force),
];

/// The closure tier and native in every provenance mode each has.
fn compiled() -> Vec<Engine> {
    let mut all = Vec::new();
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

/// Every shape over the two host constants: a `const` over each, read
/// by a computing node, by a string interpolation, by a tile hole and a
/// branch, and as an output; a `default_or` over each; and each, as a
/// `const` and directly, into `mod_wire`'s divisor, which does not take
/// a `None` and declares a constraint the strict-wire pass checks.
const HOST: &str = "pragma strict_values\n\
    input cycle: u64\n\
    const c := host_none_u64()\n\
    const cu := host_unwritten_u64()\n\
    sum := cycle + c\n\
    sumu := cycle + cu\n\
    s := \"v={c}\"\n\
    su := \"v={cu}\"\n\
    d := default_or(c, 7)\n\
    du := default_or(cu, 8)\n\
    m := mod_wire(cycle + 5, c)\n\
    mu := mod_wire(cycle + 5, cu)\n\
    md := mod_wire(cycle + 5, host_none_u64())\n\
    mdu := mod_wire(cycle + 5, host_unwritten_u64())\n\
    tile t : text := \"c=${c} cu=${cu} [@if c {T} @else {F}]\"\n\
    tile tj : json := {\"c\": ${c}, \"cu\": ${cu}}\n\
    oc := c\n\
    ocu := cu\n";

/// What Rule 1 gives each output of [`HOST`] on every cycle.
fn host_expected() -> Vec<(&'static str, Value)> {
    vec![
        ("c", Value::None),
        ("cu", Value::None),
        ("sum", Value::None),
        ("sumu", Value::None),
        ("s", Value::None),
        ("su", Value::None),
        ("d", Value::U64(7)),
        ("du", Value::U64(8)),
        ("m", Value::None),
        ("mu", Value::None),
        ("md", Value::None),
        ("mdu", Value::None),
        // A hole reading `None` writes nothing in text, and a branch
        // on it takes its else arm (polytile.md §4.3, §5.8).
        ("t", Value::Str("c= cu= [F]".into())),
        ("tj", Value::Str("{\"c\": null, \"cu\": null}".into())),
        ("oc", Value::None),
        ("ocu", Value::None),
    ]
}

fn assert_outputs(k: &mut dyn Kernel, engine: Engine, expected: &[(&str, Value)]) {
    for cycle in 0..3u64 {
        k.put_coordinates(&[cycle]);
        for (name, want) in expected {
            assert_eq!(&k.pull(name), want, "{engine}: `{name}` at cycle {cycle}");
            let by_position = polydat::kernel::Accessor::bind(&mut *k, &[name])
                .unwrap_or_else(|e| panic!("{engine}: {e}"))
                .pull_at(0);
            assert_eq!(
                &by_position, want,
                "{engine}: `{name}` by index at cycle {cycle}"
            );
        }
    }
}

/// The interpreter, under every cone mode, gives every shape Rule 1's
/// answer: a computing node, an interpolation and `mod_wire` answer
/// `None`, `default_or` its fallback, a tile hole nothing in text and
/// `null` at a JSON value position, and the output itself `None`. The
/// strict-wire pass skips each divisor with the `ConstantNone` reason
/// and inserts no guard, and nothing panics.
#[test]
fn a_none_constant_propagates_without_a_guard_on_the_interpreter() {
    let expected = host_expected();
    for engine in INTERPRETERS {
        let mut log = CompileEventLog::new();
        let asm = compile_to_assembler(HOST, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("{e}\n{HOST}"));
        let mut k = asm
            .compile_logged(engine, &mut log)
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{HOST}"));
        for sink in ["m", "mu", "md", "mdu"] {
            let skipped = log.events().iter().any(|e| {
                matches!(
                    e,
                    CompileEvent::AssertionSkipped { to_node, reason, .. }
                        if to_node == sink && reason == "constant source is None"
                )
            });
            assert!(
                skipped,
                "{engine}: `{sink}`'s divisor is skipped as a None constant: {:?}",
                log.events()
            );
        }
        let inserted: Vec<&CompileEvent> = log
            .events()
            .iter()
            .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
            .collect();
        assert!(inserted.is_empty(), "{engine}: no guard: {inserted:?}");
        assert_outputs(k.as_mut(), engine, &expected);
    }
}

/// A compiled engine runs every node through its compiled form, and a
/// node that answers `None` of its own accord has none, since slot bits
/// cannot say `None`. Every compiled engine, in every provenance mode,
/// refuses the program and names the node; none builds it and answers
/// something in place of the `None`.
#[test]
fn every_compiled_engine_refuses_a_none_constant_with_no_compiled_form() {
    for engine in compiled().into_iter().chain(pure_native()) {
        let refused = compile(HOST, &CompileOptions::default().engine(engine))
            .err()
            .unwrap_or_else(|| panic!("{engine}: a node with no compiled form builds"));
        let message = refused.to_string();
        assert!(
            message.contains("host_none_u64") || message.contains("host_unwritten_u64"),
            "{engine}: the refusal names the node: {message}"
        );
    }
}

/// The library's own `const` that is `None`: an expression over an
/// extern with no value, falling back to the const's own input slot,
/// which nothing writes. Every engine that carries a `None` gives the
/// shapes of [`HOST`] the same answers, and pure native, which carries
/// none, refuses the const at initialization.
#[test]
fn a_const_over_an_unset_extern_propagates_on_every_engine() {
    let src = "pragma strict_values\n\
        input cycle: u64\n\
        extern unset: u64\n\
        const c := unset + 1\n\
        sum := cycle + c\n\
        s := \"v={c}\"\n\
        d := default_or(c, 7)\n\
        m := mod_wire(cycle + 5, c)\n\
        tile t : text := \"c=${c} [@if c {T} @else {F}]\"\n\
        tile tj : json := {\"c\": ${c}}\n\
        oc := c\n";
    let expected = vec![
        ("c", Value::None),
        ("sum", Value::None),
        ("s", Value::None),
        ("d", Value::U64(7)),
        ("m", Value::None),
        ("t", Value::Str("c= [F]".into())),
        ("tj", Value::Str("{\"c\": null}".into())),
        ("oc", Value::None),
    ];
    for engine in INTERPRETERS.into_iter().chain(compiled()) {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_outputs(k.as_mut(), engine, &expected);
    }
    for engine in pure_native() {
        let refused = compile(src, &CompileOptions::default().engine(engine))
            .err()
            .unwrap_or_else(|| panic!("{engine}: a const that is None initializes"));
        let message = refused.to_string();
        assert!(
            message.contains("the const 'c'") && message.contains("extern 'unset'"),
            "{engine}: the refusal names the const and the extern: {message}"
        );
    }
}

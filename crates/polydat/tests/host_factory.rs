// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A host's own `NodeFactory` (library_catalog.md, "Host-registered
//! nodes"): linked into the registry with a `FactoryRegistration`, it is
//! listed with the built-in library, and the compiler builds every call
//! to one of its functions through its `build`, on every engine.
//!
//! The factory is linked into the process's registry, so this file is a
//! test binary of its own.

use std::sync::Mutex;

use polydat::ast::{PolydatNode, PortType, SlotType, Value};
use polydat::compile::assembly::WireRef;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::dsl::factories::{NodeFactory, PolydatRuntime};
use polydat::dsl::factory::{BuildContext, ConstArg, build_node};
use polydat::dsl::registry::{FactoryRegistration, FuncCategory, FuncSig, ParamSpec, lookup};
use polydat::{Engine, JitMode, Provenance};

/// `counted_mod(x, m)`: `mod(x, m)`, built by the host. The factory
/// records the binding each build was for, so a test sees which
/// compiles called it, and refuses a zero modulus in `validate`.
struct CountingFactory {
    built_for: Mutex<Vec<String>>,
}

static SIGS: &[FuncSig] = &[FuncSig::new(
    "counted_mod",
    FuncCategory::Arithmetic,
    &[
        ParamSpec::wire("x"),
        ParamSpec::new("m", SlotType::ConstU64).with_example("7"),
    ],
)
.with_description("mod, built by a host factory that records its builds")
.with_output_port(PortType::U64)];

impl NodeFactory for CountingFactory {
    fn signatures(&self) -> &[FuncSig] {
        SIGS
    }

    fn validate(&self, _name: &str, consts: &[ConstArg]) -> Result<(), String> {
        match consts.first() {
            Some(ConstArg::Int(0)) => Err("the modulus must not be zero".into()),
            _ => Ok(()),
        }
    }

    fn build(
        &self,
        ctx: &BuildContext,
        _name: &str,
        wires: &[WireRef],
        wire_types: &[PortType],
        consts: &[ConstArg],
    ) -> Result<Box<dyn PolydatNode>, String> {
        self.built_for
            .lock()
            .unwrap()
            .push(ctx.binding().unwrap_or("").to_string());
        build_node(ctx, "mod", wires, wire_types, consts)
    }
}

static FACTORY: CountingFactory = CountingFactory {
    built_for: Mutex::new(Vec::new()),
};

polydat::inventory::submit! {
    FactoryRegistration { factory: &FACTORY }
}

fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Auto));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

fn built_for(binding: &str) -> bool {
    FACTORY
        .built_for
        .lock()
        .unwrap()
        .iter()
        .any(|b| b == binding)
}

#[test]
fn the_compiler_builds_a_host_factorys_node_through_it_on_every_engine() {
    for engine in every_engine() {
        // A binding name of its own per engine, so the record says which
        // compile called the factory whatever else runs alongside.
        let binding = format!(
            "r_{}",
            format!("{engine}").replace(['(', ')', ' ', '-'], "_")
        );
        let src = format!("input cycle: u64\n{binding} := counted_mod(cycle, 7)\n");
        let mut k = compile(&src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert!(
            built_for(&binding),
            "{engine}: the factory built `{binding}`"
        );
        k.put_coordinates(&[23]);
        assert_eq!(k.pull(&binding), Value::U64(23 % 7), "{engine}");
    }
}

#[test]
fn a_host_factorys_validate_refuses_a_constant_before_build() {
    let src = "input cycle: u64\nrefused := counted_mod(cycle, 0)\n";
    for engine in every_engine() {
        let err = compile(src, &CompileOptions::default().engine(engine))
            .err()
            .unwrap_or_else(|| panic!("{engine}: a zero modulus compiles"));
        assert!(
            err.to_string().contains("the modulus must not be zero"),
            "{engine}: {err}"
        );
    }
    assert!(!built_for("refused"), "build ran after validate refused");
}

/// A constant of the wrong kind is refused before the host's factory
/// sees it: neither its `validate` nor its `build` runs, so the
/// factory never reads a made-up value.
#[test]
fn a_host_factorys_constant_of_the_wrong_kind_is_refused_before_validate() {
    for engine in every_engine() {
        let src = "input cycle: u64\nwrong_kind := counted_mod(cycle, \"7\")\n";
        let err = compile(src, &CompileOptions::default().engine(engine))
            .err()
            .unwrap_or_else(|| panic!("{engine}: a string modulus compiles"));
        assert!(
            err.to_string()
                .contains("counted_mod: m expects u64, got string \"7\""),
            "{engine}: {err}"
        );
    }
    let err = build_node(
        &BuildContext::with_binding("wrong_kind_direct"),
        "counted_mod",
        &[WireRef::input("x")],
        &[PortType::U64],
        &[ConstArg::Float(7.0)],
    )
    .err()
    .expect("a float modulus is refused");
    assert!(
        err.contains("counted_mod: m expects u64, got float 7.0"),
        "{err}"
    );
    assert!(!built_for("wrong_kind"), "build ran for a string modulus");
    assert!(
        !built_for("wrong_kind_direct"),
        "build ran for a float modulus"
    );
}

/// `apply_u64(x, f)`: `f(x)`, where `f` is a function of the type
/// `fn(u64) -> u64` the program passes (module_system.md §8), which the
/// node calls with the value it reads.
struct ApplyU64 {
    meta: polydat::ast::NodeMeta,
    f: polydat::derive_support::NodeFunction,
}

impl ApplyU64 {
    fn apply(f: &polydat::derive_support::NodeFunction, x: u64) -> u64 {
        f.function()
            .expect("a function the program passed")
            .call(&[Value::U64(x)])
            .as_u64()
    }
}

impl PolydatNode for ApplyU64 {
    fn meta(&self) -> &polydat::ast::NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        outputs[0] = Value::U64(Self::apply(&self.f, inputs[0].as_u64()));
    }

    fn compiled_slot(
        &self,
        _wire_types: &[PortType],
        _engine: Engine,
    ) -> Option<polydat::ast::CompiledSlotKit> {
        let f = self.f.clone();
        Some(polydat::ast::CompiledSlotKit::new(
            Vec::new(),
            move |inputs: &[u64], outputs: &mut [u64], _: &mut [polydat::ast::ScratchBuf]| {
                outputs[0] = ApplyU64::apply(&f, inputs[0]);
            },
        ))
    }
}

struct ApplyFactory;

static APPLY_SIGS: &[FuncSig] = &[FuncSig::new(
    "apply_u64",
    FuncCategory::Arithmetic,
    &[
        ParamSpec::wire("x"),
        ParamSpec::new("f", SlotType::ConstStr)
            .with_example("u64_inc")
            .takes_function("fn(u64) -> u64"),
    ],
)
.with_description("a function the program passes, applied to x by a host's node")
.with_output_port(PortType::U64)];

impl NodeFactory for ApplyFactory {
    fn signatures(&self) -> &[FuncSig] {
        APPLY_SIGS
    }

    fn build(
        &self,
        _ctx: &BuildContext,
        _name: &str,
        _wires: &[WireRef],
        _wire_types: &[PortType],
        consts: &[ConstArg],
    ) -> Result<Box<dyn PolydatNode>, String> {
        let f = consts
            .first()
            .and_then(polydat::derive_support::NodeFunction::from_const_arg)
            .filter(|f| f.function().is_some())
            .ok_or("f is a function")?;
        Ok(Box::new(ApplyU64 {
            meta: polydat::ast::NodeMeta {
                name: "apply_u64".into(),
                ins: vec![
                    polydat::ast::Slot::Wire(polydat::ast::Port::new("x", PortType::U64)),
                    polydat::ast::Slot::const_str("f", f.shown()),
                ],
                outs: vec![polydat::ast::Port::new("output", PortType::U64)],
            },
            f,
        }))
    }
}

static APPLY: ApplyFactory = ApplyFactory;

polydat::inventory::submit! {
    FactoryRegistration { factory: &APPLY }
}

/// A host node's function parameter takes a partial application whose
/// hole is a wire of the node it calls, and is refused one whose hole is
/// one of that node's constants: a constant takes a value fixed for the
/// kernel's life, and the host's node fills the hole with a value it
/// computes on each call. Refused at the build, naming both nodes, the
/// parameter and its type, on every engine.
#[test]
fn a_host_nodes_function_parameter_refuses_an_open_constant() {
    let mut engines = every_engine();
    engines.push(Engine::Interpreter(JitMode::Auto));
    for p in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        engines.push(Engine::Closures(p));
        if cfg!(feature = "jit") && p != Provenance::Push {
            engines.push(Engine::Native(p));
        }
    }
    let wired = "input cycle: u64\ny := apply_u64(cycle, f: hash_range(_, 100))\n";
    let open = "input cycle: u64\ny := apply_u64(cycle, f: hash_range(7, _))\n";
    let want = "line 2, col 26: `apply_u64`: its parameter `f` takes the function type \
                fn(u64) -> u64, and hash_range: max takes a value fixed for the kernel's life; \
                `hash_range(7, _)` leaves it open, and `apply_u64` fills it with a value it \
                computes on each call (module_system.md §8)";
    let reference = {
        let mut k = compile(wired, &CompileOptions::default().engine(engines[0]))
            .unwrap_or_else(|e| panic!("{e}"));
        (0..4u64)
            .map(|c| {
                k.put_coordinates(&[c]);
                k.pull("y")
            })
            .collect::<Vec<_>>()
    };
    assert!(reference.iter().all(|v| v.as_u64() < 100), "{reference:?}");
    for engine in engines {
        let mut k = compile(wired, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let got: Vec<Value> = (0..4u64)
            .map(|c| {
                k.put_coordinates(&[c]);
                k.pull("y")
            })
            .collect();
        assert_eq!(got, reference, "{engine}");
        match compile(open, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{open}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}"),
        }
    }
}

#[test]
fn a_host_factorys_functions_are_listed_with_the_library() {
    assert!(lookup("counted_mod").is_some());
    let grouped = PolydatRuntime::new().by_category();
    let arithmetic = grouped
        .iter()
        .find(|(c, _)| *c == FuncCategory::Arithmetic)
        .expect("an arithmetic category");
    assert!(arithmetic.1.iter().any(|s| s.name == "counted_mod"));
    assert!(arithmetic.1.iter().any(|s| s.name == "mod"));
}

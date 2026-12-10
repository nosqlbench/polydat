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
use polydat::dsl::compile::{CompileOptions, compile_polydat_with_engine};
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
        let mut k = compile_polydat_with_engine(&src, engine, &CompileOptions::default(), None)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert!(
            built_for(&binding),
            "{engine}: the factory built `{binding}`"
        );
        k.set_inputs(&[23]);
        assert_eq!(k.pull(&binding), Value::U64(23 % 7), "{engine}");
    }
}

#[test]
fn a_host_factorys_validate_refuses_a_constant_before_build() {
    let src = "input cycle: u64\nrefused := counted_mod(cycle, 0)\n";
    for engine in every_engine() {
        let err = compile_polydat_with_engine(src, engine, &CompileOptions::default(), None)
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
        let err = compile_polydat_with_engine(src, engine, &CompileOptions::default(), None)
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

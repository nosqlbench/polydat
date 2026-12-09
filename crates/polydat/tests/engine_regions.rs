// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A kernel describes how its own engine placed the program
//! (`Kernel::regions`, engines.md §3.5): every execution region with
//! its kind and the nodes in it, why a node outside a native segment
//! is outside one, and the region that produces a named output.
//!
//! On every engine the description holds each node of the program
//! exactly once, its counts by kind are `Kernel::plan`'s, and a named
//! output's region holds the node that carries the name. The
//! placements and reasons below are the ones each engine reports for
//! two small programs.

use polydat::{Engine, EngineRegions, JitMode, Kernel, NotNative, Provenance, RegionKind};

/// The example of engines.md §2: `default_or` handles a `None` itself.
const FALLBACK: &str = "input x: u64\n\
                        a := hash(x)\n\
                        c := add(a, 1)\n\
                        s := default_or(c, 9)\n\
                        b := hash(c + s)\n";

/// One node for each reason an engine has to keep a node out of
/// native code: an extern with no value, a node that handles `None`, a
/// 128-bit port, and a nondeterministic node.
const REASONS: &str = "input x: u64\n\
                       extern e: u64\n\
                       t := add(e, 1)\n\
                       j := to_json(x)\n\
                       w := printf(\"{}-{}\", x, t)\n\
                       r := x as u128\n\
                       #[allow(nondeterministic)]\n\
                       n := random_range(0, 10)\n\
                       m := add(n, 1)\n";

const MIXED: &str = "input cycle: u64\n\
                     h := hash(cycle)\n\
                     bucket := mod(h, 1000)\n\
                     scaled := add(mul(bucket, 3), 7)\n\
                     label := format_u64(scaled, 10)\n\
                     name := combinations(h, \"0-9A-F;0-9;A-Z\")\n";

fn engines() -> Vec<Engine> {
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for provenance in [Provenance::Raw, Provenance::PushPull, Provenance::Auto] {
        engines.push(Engine::Closures(provenance));
        engines.push(Engine::Native(provenance));
    }
    if cfg!(feature = "jit") {
        engines.push(Engine::PureNative(Provenance::PushPull));
    }
    engines
}

fn kernel(src: &str, engine: Engine) -> Box<dyn Kernel> {
    let options = polydat::dsl::compile::CompileOptions::default();
    polydat::dsl::compile::compile_polydat_with_engine(src, engine, &options, None)
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

/// Every node of a description as `names = function`, sorted.
fn nodes_of(regions: &EngineRegions) -> Vec<String> {
    let mut nodes: Vec<String> = regions
        .regions
        .iter()
        .flat_map(|region| region.nodes.iter().map(|node| node.to_string()))
        .collect();
    nodes.sort();
    nodes
}

/// The region that holds the node named `name`: its kind, the names of
/// the nodes in it, and why the named node is not native.
#[cfg(feature = "jit")]
fn placed(regions: &EngineRegions, name: &str) -> (RegionKind, Vec<String>, Option<NotNative>) {
    let (_, region) = regions
        .region_of_output(name)
        .unwrap_or_else(|| panic!("no region for `{name}`"));
    let node = region
        .nodes
        .iter()
        .find(|node| node.names.iter().any(|n| n == name))
        .unwrap_or_else(|| panic!("the region of `{name}` holds no node of that name"));
    let members = region
        .nodes
        .iter()
        .map(|node| node.names.join(","))
        .collect();
    (region.kind, members, node.not_native.clone())
}

/// On every engine the description is of the whole program and agrees
/// with the plan: the same nodes whichever engine reports them, each in
/// one region, the plan's counts, and for each named output a region
/// that holds the node of that name. A node has a reason exactly when
/// it is outside a native segment.
#[test]
fn every_engine_describes_the_whole_program_and_agrees_with_its_plan() {
    for src in [FALLBACK, REASONS, MIXED] {
        let reference = nodes_of(&kernel(src, Engine::Interpreter(JitMode::Off)).regions());
        assert!(!reference.is_empty());
        for engine in engines() {
            let k = kernel(src, engine);
            let regions = k.regions();
            assert_eq!(regions.plan(), k.plan(), "{engine}\n{src}");
            assert_eq!(nodes_of(&regions), reference, "{engine}\n{src}");
            for region in &regions.regions {
                assert!(!region.nodes.is_empty(), "{engine}: an empty region");
                if region.kind != RegionKind::NativeSegment {
                    assert_eq!(region.nodes.len(), 1, "{engine}: {region:?}");
                }
                for node in &region.nodes {
                    assert_eq!(
                        node.not_native.is_none(),
                        region.kind == RegionKind::NativeSegment,
                        "{engine}: {node:?}"
                    );
                }
            }
            for name in k.output_names() {
                let (index, region) = regions
                    .region_of_output(&name)
                    .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
                assert!(std::ptr::eq(region, &regions.regions[index]), "{engine}");
                assert!(
                    region.nodes.iter().any(|node| node.names.contains(&name)),
                    "{engine}: the region of `{name}` is {region:?}"
                );
            }
            assert!(regions.region_of_output("no_such_output").is_none());
        }
    }
}

/// An engine that builds no native code says so of every node: the
/// closures engine and an interpreter with cones off, and, in a build
/// without the `jit` feature, every engine.
#[test]
fn an_engine_without_native_code_gives_that_reason_for_every_node() {
    let mut engines = vec![
        (
            Engine::Interpreter(JitMode::Off),
            RegionKind::InterpretedNode,
        ),
        (Engine::Closures(Provenance::Raw), RegionKind::ClosureStep),
    ];
    if !cfg!(feature = "jit") {
        engines.push((
            Engine::Interpreter(JitMode::Auto),
            RegionKind::InterpretedNode,
        ));
        engines.push((Engine::Native(Provenance::Raw), RegionKind::ClosureStep));
    }
    for (engine, kind) in engines {
        for region in kernel(REASONS, engine).regions().regions {
            assert_eq!(region.kind, kind, "{engine}");
            assert_eq!(
                region.nodes[0].not_native,
                Some(NotNative::EngineBuildsNoNativeCode),
                "{engine}: {region:?}"
            );
        }
    }
}

/// The example of engines.md §2, as each engine places it. The
/// interpreter fuses the two runs either side of `default_or`, which
/// stays out because a `None` could reach it from the constant beside
/// it; the native engine, whose segment holds that constant's
/// consumers too, takes all of it; pure native is one function.
#[cfg(feature = "jit")]
#[test]
fn the_fallback_example_is_placed_as_each_engine_places_it() {
    let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    let interpreter = kernel(FALLBACK, Engine::Interpreter(JitMode::Auto)).regions();
    assert_eq!(
        placed(&interpreter, "a"),
        (RegionKind::NativeSegment, names(&["a", "c"]), None)
    );
    assert_eq!(placed(&interpreter, "c"), placed(&interpreter, "a"));
    assert_eq!(
        placed(&interpreter, "b"),
        (RegionKind::NativeSegment, names(&["b__anon_1", "b"]), None)
    );
    assert_eq!(
        placed(&interpreter, "s"),
        (
            RegionKind::InterpretedNode,
            names(&["s"]),
            Some(NotNative::ConsumesNone)
        )
    );
    // An input's port alone is not worth a segment, until every
    // eligible node is forced into one.
    assert_eq!(
        placed(&interpreter, "x"),
        (
            RegionKind::InterpretedNode,
            names(&["x"]),
            Some(NotNative::TooSmall)
        )
    );
    let forced = kernel(FALLBACK, Engine::Interpreter(JitMode::Force)).regions();
    assert_eq!(
        placed(&forced, "x"),
        (RegionKind::NativeSegment, names(&["x"]), None)
    );
    // The constant has no name, and is evaluated once on either.
    for regions in [&interpreter, &forced] {
        let constant = regions
            .regions
            .iter()
            .flat_map(|region| &region.nodes)
            .find(|node| node.function == "const_u64")
            .expect("the literal 9");
        assert!(constant.names.is_empty());
        assert_eq!(constant.not_native, Some(NotNative::EvaluatedOnce));
        assert_eq!(constant.to_string(), "const_u64");
    }

    let native = kernel(FALLBACK, Engine::Native(Provenance::Raw)).regions();
    let (kind, members, why) = placed(&native, "s");
    assert_eq!((kind, why), (RegionKind::NativeSegment, None));
    assert_eq!(members, names(&["a", "c", "s", "b__anon_1", "b", "x"]));
    for name in ["a", "c", "b", "x"] {
        assert_eq!(placed(&native, name).1, members, "{name}");
    }

    let pure = kernel(FALLBACK, Engine::PureNative(Provenance::PushPull)).regions();
    assert_eq!(pure.regions.len(), 1);
    assert_eq!(pure.regions[0].kind, RegionKind::NativeSegment);
    assert_eq!(pure.regions[0].nodes.len(), 7);
}

/// Each reason, on the engine that gives it.
#[cfg(feature = "jit")]
#[test]
fn a_node_outside_native_code_has_the_reason_its_engine_found() {
    let why = |regions: &EngineRegions, name: &str| placed(regions, name).2;

    let interpreter = kernel(REASONS, Engine::Interpreter(JitMode::Auto)).regions();
    assert_eq!(why(&interpreter, "n"), Some(NotNative::NotPure));
    assert_eq!(
        why(&interpreter, "r"),
        Some(NotNative::BoundaryType(polydat::ast::PortType::U128))
    );
    assert_eq!(why(&interpreter, "j"), Some(NotNative::ConsumesNone));
    // `t` waits on an extern, so it is evaluated when its scope is
    // initialized, not per cycle.
    assert_eq!(why(&interpreter, "t"), Some(NotNative::EvaluatedOnce));
    assert_eq!(why(&interpreter, "m"), Some(NotNative::TooSmall));
    assert_eq!(
        why(&interpreter, "r").unwrap().to_string(),
        "a u128 port, which a native boundary cannot carry"
    );

    let native = kernel(REASONS, Engine::Native(Provenance::Raw)).regions();
    assert_eq!(why(&native, "j"), Some(NotNative::ConsumesNone));
    for name in ["e", "t", "w"] {
        assert_eq!(
            placed(&native, name),
            (
                RegionKind::ClosureStep,
                vec![name.to_string()],
                Some(NotNative::ReadsUnsetExtern)
            ),
            "{name}"
        );
    }
    // What the interpreter keeps out for its purity or its width, the
    // native engine holds in a segment.
    for name in ["n", "m", "r"] {
        assert_eq!(placed(&native, name).0, RegionKind::NativeSegment, "{name}");
    }
}

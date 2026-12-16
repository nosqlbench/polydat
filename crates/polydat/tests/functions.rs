// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Function parameters and partial application on every engine and
//! provenance mode (module_system.md §8): a module parameter of a
//! function type takes, at build, a formal module or a library node by
//! name, or a partial application with explicit holes; inlining
//! substitutes it where the body calls the parameter, so a program that
//! passes a function answers what the program inlined by hand answers,
//! and runs where it would. A hole may rename its parameter, a body calls
//! a function by its holes' names, and a function parameter may be passed
//! on. A variadic node is a function, by name and with holes; `fn() -> T`
//! takes a function of no parameters; and a hole may leave a node's
//! constant open, which each call of the function fills. Every refusal of
//! the boundary that keeps functions second class is checked by its exact
//! text.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile, compile_checked};
use polydat::{Engine, JitMode, Kernel, Provenance, RegionKind};

/// The interpreter with each cone mode, and each engine in every
/// provenance mode it has, where the build has it: the closure tier in
/// all four, native in all but push alone, pure native raw and
/// push-pull.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for provenance in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(provenance));
    }
    if cfg!(feature = "jit") {
        for provenance in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(provenance));
        }
        for provenance in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(provenance));
        }
    }
    all
}

fn kernel(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

/// The refusal of `src`, on the default engine.
fn refusal(src: &str) -> String {
    match compile(src, &CompileOptions::default()) {
        Ok(_) => panic!("expected a refusal of:\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// The refusal of `src` on every engine, which all refuse it alike.
fn refused_on_every_engine(src: &str) -> String {
    let want = refusal(src);
    for engine in engines() {
        match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}"),
        }
    }
    want
}

/// `names` read after the coordinates are put to `cycle`.
fn read(k: &mut dyn Kernel, cycle: u64, names: &[&str]) -> Vec<Value> {
    k.put_coordinates(&[cycle]);
    names.iter().map(|n| k.pull(n)).collect()
}

/// `names` of `src` over cycles 0 to 5, on every engine, against `names`
/// of `inlined` on the same engine: the program that passes a function
/// answers what the one written out by hand answers.
fn agrees_with_inlined(src: &str, inlined: &str, names: &[&str]) {
    for engine in engines() {
        let mut k = kernel(src, engine);
        let mut by_hand = kernel(inlined, engine);
        for cycle in 0..6 {
            let got = read(k.as_mut(), cycle, names);
            let want = read(by_hand.as_mut(), cycle, names);
            assert_eq!(got, want, "{engine}, cycle {cycle}:\n{src}");
            assert!(
                got.iter().all(|v| !matches!(v, Value::None)),
                "{engine}, cycle {cycle}: {got:?}"
            );
        }
    }
}

const TWICE: &str = "input cycle: u64
twice(f: fn(f64) -> f64, x: f64) -> (y: f64) := {
    y := f(f(x))
}
scale(k: f64, x: f64) -> (y: f64) := { y := k * x }
v := cycle as f64
";

/// `twice` over a formal module by name, a library node by name, and a
/// partial application by name and by position, each against the program
/// with the calls written out.
#[test]
fn twice_takes_a_module_a_node_and_a_partial_application() {
    let src = format!(
        "{TWICE}half(x: f64) -> (y: f64) := {{ y := x * 0.5 }}
by_module := twice(half, v)
by_node := twice(f64_neg, v)
by_name := twice(scale(k: 1.5, x: _), v)
by_position := twice(scale(1.5, _), v)
of_a_node := twice(f64_add(a: 0.25, b: _), v)
"
    );
    let inlined = "input cycle: u64
v := cycle as f64
by_module := (v * 0.5) * 0.5
by_node := f64_neg(f64_neg(v))
by_name := 1.5 * (1.5 * v)
by_position := 1.5 * (1.5 * v)
of_a_node := 0.25 + (0.25 + v)
";
    agrees_with_inlined(
        &src,
        inlined,
        &[
            "by_module",
            "by_node",
            "by_name",
            "by_position",
            "of_a_node",
        ],
    );
    let mut k = kernel(&src, Engine::default());
    assert_eq!(
        read(k.as_mut(), 2, &["by_name", "by_node"]),
        [Value::F64(4.5), Value::F64(2.0)]
    );
}

/// A library node whose constant the partial application fills is a
/// function of its wire: `hash_range(_, 100)` is `fn(u64) -> u64`.
#[test]
fn a_partial_application_fills_a_nodes_constant() {
    let src = "input cycle: u64
apply(f: fn(u64) -> u64, x: u64) -> (y: u64) := { y := f(x) }
h := apply(hash_range(_, 100), cycle)
";
    let inlined = "input cycle: u64\nh := hash_range(cycle, 100)\n";
    agrees_with_inlined(src, inlined, &["h"]);
}

/// A hole renames its parameter with `as`, and a body that calls the
/// function by name uses the holes' names, aliases included; a `type`
/// alias names the function type.
#[test]
fn a_body_calls_a_partial_function_by_its_holes_names() {
    let src = "input cycle: u64
type Pick := fn(f64, f64) -> f64
by_name(step: Pick, a: f64, b: f64) -> (y: f64) := {
    y := step(weight: b, extrema: a)
}
mix(lo: f64, hi: f64, w: f64) -> (y: f64) := { y := lo + w * (hi - lo) }
v := cycle as f64
m := by_name(mix(lo: _ as extrema, hi: 10.0, w: _ as weight), v, 0.25)
plain := by_name(mix(lo: _, hi: 10.0, w: _), v, 0.25)
";
    let inlined = "input cycle: u64
v := cycle as f64
m := v + 0.25 * (10.0 - v)
plain := v + 0.25 * (10.0 - v)
";
    // The body names `extrema` and `weight`, which only the aliased
    // function has.
    let only_m = src.replace(
        "plain := by_name(mix(lo: _, hi: 10.0, w: _), v, 0.25)\n",
        "",
    );
    agrees_with_inlined(
        &only_m,
        &inlined.replace("plain := v + 0.25 * (10.0 - v)\n", ""),
        &["m"],
    );
    assert_eq!(
        refusal(src),
        "line 4, col 10: `step` has no parameter named `weight`; its parameters are `lo`, \
         `w`; `step` is the function parameter fn(f64, f64) -> f64 of `by_name` \
         (module_system.md §8)"
    );
}

/// A function parameter is passed on to another module's function
/// parameter, by name and by position, and the function reaches the
/// inner body: `quad` is `twice` of `twice`.
#[test]
fn a_function_parameter_is_passed_on() {
    let src = format!(
        "{TWICE}quad(g: fn(f64) -> f64, x: f64) -> (y: f64) := {{
    y := twice(g, twice(f: g, x: x))
}}
q := quad(scale(k: 2.0, x: _), v)
nested := twice(twice(f: scale(k: 3.0, x: _), x: _), v)
"
    );
    let inlined = "input cycle: u64
v := cycle as f64
q := 2.0 * (2.0 * (2.0 * (2.0 * v)))
nested := 3.0 * (3.0 * (3.0 * (3.0 * v)))
";
    agrees_with_inlined(&src, inlined, &["q", "nested"]);
}

/// A function answers a record, which a body binds and reads the members
/// of.
#[test]
fn a_function_answers_a_record() {
    let src = "input cycle: u64
type Step := {jump: f64, up: bool}
probe(f: fn(f64) -> Step, x: f64) -> (y: f64, up: bool) := {
    s := f(x)
    y := s.jump + f(x).jump
    up := s.up
}
step(base: f64, x: f64) -> (jump: f64, up: bool) := {
    jump := x - base
    up := x > base
}
(y, up) := probe(step(base: 2.0, x: _), cycle as f64)
";
    let inlined = "input cycle: u64
y := ((cycle as f64) - 2.0) + ((cycle as f64) - 2.0)
up := (cycle as f64) > 2.0
";
    agrees_with_inlined(src, inlined, &["y", "up"]);
}

/// A name in a function position is a function, not a wire the program
/// reads: the checked compile reports no input of that name.
#[test]
fn a_function_by_name_is_no_input() {
    let src = format!("{TWICE}n := twice(f64_neg, v)\n");
    let (built, report) = compile_checked(&src, &CompileOptions::default());
    let mut k = built.unwrap_or_else(|e| panic!("{e}"));
    assert!(
        report
            .warnings()
            .iter()
            .all(|w| !w.message.contains("f64_neg")),
        "{:?}",
        report.warnings()
    );
    assert_eq!(k.input_names(), ["cycle"]);
    assert_eq!(read(k.as_mut(), 3, &["n"]), [Value::F64(3.0)]);
}

/// An inlined partial application runs where its body would: on the
/// native engines every node of `twice(scale(k: 1.5, x: _), v)` is in
/// a native segment, as every node of `1.5 * (1.5 * v)` is.
#[test]
fn an_inlined_partial_application_stays_native() {
    if !cfg!(feature = "jit") {
        return;
    }
    let src = format!("{TWICE}a := twice(scale(k: 1.5, x: _), v)\n");
    let inlined = "input cycle: u64\nv := cycle as f64\na := 1.5 * (1.5 * v)\n";
    for engine in [
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::PushPull),
        Engine::PureNative(Provenance::Raw),
        Engine::Interpreter(JitMode::Force),
    ] {
        for program in [src.as_str(), inlined] {
            let k = kernel(program, engine);
            let regions = k.regions();
            let (_, region) = regions
                .region_of_output("a")
                .unwrap_or_else(|| panic!("{engine}: no region for `a`"));
            assert_eq!(
                region.kind,
                RegionKind::NativeSegment,
                "{engine}:\n{program}"
            );
            let multiplies: Vec<_> = regions
                .regions
                .iter()
                .filter(|r| r.nodes.iter().any(|n| n.function == "f64_mul"))
                .collect();
            assert!(!multiplies.is_empty(), "{engine}");
            assert!(
                multiplies
                    .iter()
                    .all(|r| r.kind == RegionKind::NativeSegment),
                "{engine}: {multiplies:?}"
            );
        }
    }
}

/// `_` is reserved: nothing is named `_`, and a hole is only a call's
/// argument.
#[test]
fn the_hole_is_a_reserved_token() {
    assert_eq!(
        refusal("input cycle: u64\n_ := cycle\n"),
        "`_` at line 2, col 1 is reserved: it is the hole of a partial application \
         (`m(a: 1, b: _)`), and names nothing; choose another name"
    );
    assert_eq!(
        refusal("input cycle: u64\nm(_: u64) -> (y: u64) := { y := 1 }\n"),
        "`_` at line 2, col 3 is reserved: it is the hole of a partial application \
         (`m(a: 1, b: _)`), and names nothing; choose another name"
    );
    assert_eq!(
        refusal("input cycle: u64\ny := _\n"),
        "`_` at line 2, col 6 is reserved: it is the hole of a partial application, written \
         only as a call's argument (`m(a: 1, b: _)`), and is no value"
    );
    assert_eq!(
        refusal("input cycle: u64\ny := hash(_ + 1)\n"),
        "the hole `_` at line 2, col 11 is the whole argument, `b: _` or `b: _ as name`, and \
         got `+` after it; a hole is no value, so nothing computes with it"
    );
    // A name that begins with `_` is an ordinary name.
    let mut k = kernel("input cycle: u64\n_x := cycle + 1\n", Engine::default());
    assert_eq!(read(k.as_mut(), 4, &["_x"]), [Value::U64(5)]);
}

/// Every refusal of the boundary, by its exact text.
#[test]
fn every_refusal_names_what_it_refuses() {
    // The argument's shape, against the parameter's type.
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(scale, v)\n")),
        "line 7, col 12: module `twice`: its parameter `f` is fn(f64) -> f64, and `scale` is \
         fn(f64, f64) -> f64; a function argument takes the parameter's arguments in order, \
         each widening to its open parameter's type, and answers a result that widens to the \
         parameter's (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(str_to_u64(_), v)\n")),
        "line 7, col 12: module `twice`: its parameter `f` is fn(f64) -> f64, and \
         `str_to_u64(_)` is fn(str) -> u64; a function argument takes the parameter's arguments \
         in order, each widening to its open parameter's type, and answers a result that \
         widens to the parameter's (module_system.md §8)"
    );
    // A value where a function is taken.
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(v, v)\n")),
        "line 7, col 12: module `twice`: its parameter `f` is the function type fn(f64) -> \
         f64, and `v` is a f64; pass a module or a library node by name, or a partial \
         application with a hole `_` for each open parameter (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(scale(k: 1.5, x: 2.0), v)\n")),
        "line 7, col 12: module `twice`: its parameter `f` is the function type fn(f64) -> \
         f64, and `scale(k: 1.5, x: 2.0)` is a call with no hole, so it is a value; pass a \
         module or a library node by name, or a partial application with a hole `_` for each \
         open parameter (module_system.md §8)"
    );
    // A hole outside a function position: bound, an operand, and a value
    // parameter's argument.
    assert_eq!(
        refusal(&format!("{TWICE}a := scale(k: 1.5, x: _)\n")),
        "line 7, col 6: `scale(k: 1.5, x: _)` has a hole `_`, so it is a function, and only a \
         function-typed module parameter takes one; fill every parameter to call it here \
         (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!("{TWICE}a := f64_add(1.0, _) * 2.0\n")),
        "line 7, col 6: `f64_add(1.0, _)` has a hole `_`, so it is a function, and only a \
         function-typed module parameter takes one; fill every parameter to call it here \
         (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(f64_neg, scale(1.0, _))\n")),
        "line 7, col 21: `scale(1.0, _)` has a hole `_`, so it is a function, and only a \
         function-typed module parameter takes one; fill every parameter to call it here \
         (module_system.md §8)"
    );
    // Two holes of one name.
    assert_eq!(
        refusal(&format!(
            "{TWICE}a := twice(scale(k: _ as z, x: _ as z), v)\n"
        )),
        "line 7, col 12: `scale(k: _ as z, x: _ as z)`: two holes are named `z`, at line 7, \
         col 21 and at line 7, col 32; each open parameter of a partial application has a \
         name of its own (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!("{TWICE}a := twice(scale(k: _ as x, x: _), v)\n")),
        "line 7, col 12: `scale(k: _ as x, x: _)`: two holes are named `x`, at line 7, col 21 \
         and at line 7, col 32; each open parameter of a partial application has a name of \
         its own (module_system.md §8)"
    );
    // An alias that is a type: a keyword, and a `type` alias.
    assert_eq!(
        refusal(&format!(
            "{TWICE}a := twice(scale(k: 1.5, x: _ as f64), v)\n"
        )),
        "line 7, col 12: `scale(k: 1.5, x: _ as f64)`: the hole `_ as f64` at line 7, col 29 \
         is named `f64`, which is a type; `as` after `_` names the open parameter and never \
         casts, so its name is no type (module_system.md §8)"
    );
    assert_eq!(
        refusal(&format!(
            "type Pair := {{a: f64, b: f64}}\n{TWICE}a := twice(scale(k: 1.5, x: _ as Pair), v)\n"
        )),
        "line 8, col 12: `scale(k: 1.5, x: _ as Pair)`: the hole `_ as Pair` at line 8, col \
         29 is named `Pair`, which is a type; `as` after `_` names the open parameter and \
         never casts, so its name is no type (module_system.md §8)"
    );
    // An alias on a filled argument is a cast to no type.
    assert_eq!(
        refusal(&format!(
            "{TWICE}a := twice(scale(k: 1.5 as extrema, x: _), v)\n"
        )),
        "unknown type `extrema` in `... as extrema` cast; `as` names a type, and renames a \
         parameter only after a hole (`b: _ as extrema`)"
    );
    // A stored function, in a wire, a list and an output.
    let keep = |body: &str| {
        format!(
            "input cycle: u64
keep(f: fn(f64) -> f64, x: f64) -> (y: f64) := {{
    {body}
    y := x
}}
scale(k: f64, x: f64) -> (y: f64) := {{ y := k * x }}
a := keep(scale(k: 1.5, x: _), cycle as f64)
"
        )
    };
    assert_eq!(
        refusal(&keep("g := f")),
        "line 3, col 5: module `keep` (line 2): its parameter `f` is a function, and `g := f` \
         reads it as a value; a function is called, or passed to a module's function \
         parameter, and is never stored in a wire, an output, a list or a cell \
         (module_system.md §8)"
    );
    assert_eq!(
        refusal(&keep("g := [f, f]")),
        "line 3, col 5: module `keep` (line 2): its parameter `f` is a function, and `g := \
         [f, f]` reads it as a value; a function is called, or passed to a module's function \
         parameter, and is never stored in a wire, an output, a list or a cell \
         (module_system.md §8)"
    );
    assert_eq!(
        refusal(&keep("shared g := f")),
        "line 3, col 12: module `keep` (line 2): its parameter `f` is a function, and `g := f` \
         reads it as a value; a function is called, or passed to a module's function \
         parameter, and is never stored in a wire, an output, a list or a cell \
         (module_system.md §8)"
    );
    assert_eq!(
        refusal(&keep("g := hash(f)")),
        "line 3, col 5: module `keep` (line 2): its parameter `f` is a function, and `g := \
         hash(f)` reads it as a value; a function is called, or passed to a module's function \
         parameter, and is never stored in a wire, an output, a list or a cell \
         (module_system.md §8)"
    );
    // A returned function, written out and through a `type` alias; and
    // a function type as a record's member.
    assert_eq!(
        refusal("input cycle: u64\nmk(x: f64) -> (y: fn(f64) -> f64) := { y := x }\na := 1\n"),
        "module 'mk' (line 2): output `y` is the function type `fn(f64) -> f64`; a module \
         answers values, and a function is never returned (module_system.md §8)"
    );
    assert_eq!(
        refusal(
            "input cycle: u64\ntype F := fn(f64) -> f64\nmk(x: f64) -> (y: F) := { y := x }\na := 1\n"
        ),
        "module 'mk' (line 3): output `y` is the function type `fn(f64) -> f64`; a module \
         answers values, and a function is never returned (module_system.md §8)"
    );
    assert_eq!(
        refusal(
            "input cycle: u64\nm(r: {f: fn(f64) -> f64}) -> (y: f64) := { y := 1.0 }\na := 1\n"
        ),
        "module 'm' (line 2): `{f: fn(f64) -> f64}`: its member `f` is the function type \
         `fn(f64) -> f64`; a record's members are values, and a function is never stored \
         (type_system.md §9)"
    );
    // Recursion, through a function parameter and through calls.
    assert_eq!(
        refusal(
            "input cycle: u64
apply(f: fn(f64) -> f64, x: f64) -> (y: f64) := { y := f(x) }
walk(x: f64) -> (y: f64) := { y := apply(walk, x) }
a := walk(cycle as f64)
"
        ),
        "line 4, col 6: module `walk` (line 3) reaches itself through a function argument: \
         `walk` → `walk` (as a function); a function argument is inlined where its parameter \
         is called, so recursion through function parameters has no end, as a module's \
         through its calls has none (module_system.md §8)"
    );
    assert_eq!(
        refusal(
            "input cycle: u64
apply(f: fn(f64) -> f64, x: f64) -> (y: f64) := { y := f(x) }
walk(x: f64) -> (y: f64) := { y := apply(scale(k: walk(x), x: _), x) }
scale(k: f64, x: f64) -> (y: f64) := { y := k * x }
a := walk(cycle as f64)
"
        ),
        "line 5, col 6: module `walk` (line 3) calls itself: `walk` → `walk`; a module is \
         inlined where it is called, so one that reaches itself has no end (module_system.md \
         §5)"
    );
    assert_eq!(
        refusal(
            "input cycle: u64
ping(x: f64) -> (y: f64) := { y := pong(x) }
pong(x: f64) -> (y: f64) := { y := ping(x) }
a := ping(cycle as f64)
"
        ),
        "line 4, col 6: module `ping` (line 2) calls itself: `ping` → `pong` → `ping`; a \
         module is inlined where it is called, so one that reaches itself has no end \
         (module_system.md §5)"
    );
    // A call of a function parameter with the wrong number of arguments,
    // and an argument of the wrong type.
    let call = |body: &str| {
        format!(
            "input cycle: u64
twice(f: fn(f64) -> f64, x: f64) -> (y: f64) := {{
    y := {body}
}}
scale(k: f64, x: f64) -> (y: f64) := {{ y := k * x }}
a := twice(scale(k: 1.5, x: _), cycle as f64)
"
        )
    };
    assert_eq!(
        refusal(&call("f(x, x)")),
        "line 3, col 10: `f` takes 1 argument (`x`), and got 2; `f` is the function \
         parameter fn(f64) -> f64 of `twice` (module_system.md §8)"
    );
    assert_eq!(
        refusal(&call("f()")),
        "line 3, col 10: `f` takes 1 argument (`x`), and `x` is not given; `f` is the \
         function parameter fn(f64) -> f64 of `twice` (module_system.md §8)"
    );
    assert_eq!(
        refusal(&call("f(\"text\")")),
        "line 3, col 12: `f` is the function parameter fn(f64) -> f64 of `twice`, and its \
         parameter `x` takes `\"text\"`, a str, which does not reach f64 (module_system.md §8)"
    );
    // A hole on a node's constant leaves it open, and the call of the
    // function passes the constant there: a value computed per cycle is
    // refused as any constant parameter refuses it.
    let apply = |arg: &str| {
        format!(
            "input cycle: u64
apply(f: fn(u64) -> u64, x: u64) -> (y: u64) := {{ y := f(x) }}
h := apply({arg}, cycle)
"
        )
    };
    assert_eq!(
        refused_on_every_engine(&apply("hash_range(cycle, _)")),
        "line 3, col 34: hash_range: max takes a value fixed for the kernel's life; `cycle` \
         reads the input `cycle`, which changes every cycle"
    );
    // A function type's parameters are values.
    assert_eq!(
        refusal(
            "input cycle: u64\nm(g: fn(fn(f64) -> f64) -> f64) -> (y: f64) := { y := 1.0 }\na := 1\n"
        ),
        "module 'm' (line 2): `fn(fn(f64) -> f64) -> f64`: its parameter is the function type \
         `fn(f64) -> f64`; a function type's parameters and result are values, since a \
         function is passed only to a module parameter (type_system.md §9)"
    );
}

/// A call of a function parameter in a tile's hole, and in a
/// projection's body, is checked against the parameter's declared type
/// where it is substituted, as a module body's call is, so the refusal
/// names the parameter (module_system.md §8). It was refused as a type
/// mismatch at the callee's input, at `line 1, col 1`. An argument that
/// reads a name the projection binds is left to the callee.
#[test]
fn a_tile_checks_a_call_of_a_function_parameter_against_its_type() {
    let want = "line 6, col 20: `f` is the function parameter fn(f64) -> f64 of `show`, and its \
                parameter `input` takes `\"a\"`, a str, which does not reach f64 \
                (module_system.md §8)";
    for tile in [
        "${f(x)}",
        "@for k in 1..3 { ${f(x)} }",
        "@if f(x) > 0.0 { big }",
    ] {
        let src = format!(
            "input cycle: u64\n\
             show(f: fn(f64) -> f64, x: str) -> (t: str) := {{\n    \
             tile s : text := \"{tile}\"\n    t := s\n}}\n\
             o := show(f64_neg, \"a\")\n"
        );
        assert_eq!(refused_on_every_engine(&src), want, "{tile}");
    }
    let src = "input cycle: u64\n\
               show(f: fn(f64) -> f64, x: f64) -> (t: str) := {\n    \
               tile s : text := \"${f(x)} @for k in 1..3 { ${f(to_f64(k))} }\"\n    t := s\n}\n\
               o := show(f64_neg, 2.0)\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(
            read(k.as_mut(), 0, &["o"]),
            [Value::Str("-2.0 -1.0-2.0".into())],
            "{engine}"
        );
    }
}

/// A tile's hole and branch condition are expressions of the scope the
/// tile stands in: a function argument there is passed by name as in a
/// binding, and a library module's call answers its declared type, so
/// `sum_of(…) + 0.5` is an `f64` sum, on every engine. Before the fix a
/// name in a function position of a hole was read as a wire (`f64_neg`
/// "is a u64"), and a stdlib reducer no binding had called yet was
/// typed `u64` under an operator.
#[test]
fn a_tile_hole_passes_a_function_by_name_and_calls_a_library_module() {
    let src = format!(
        "{TWICE}tile t : text := \"${{twice(f64_neg, v)}} ${{sum_of(for i in 1..4, map: to_f64(_)) + 0.5}} \
         @if twice(f64_neg, v) > 1.0 {{ big }} @for k in 1..3 {{ ${{twice(f64_neg, to_f64(k))}} }}\"\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        assert_eq!(
            read(k.as_mut(), 2, &["t"]),
            [Value::Str("2.0 6.5 big 1.02.0".into())],
            "{engine}"
        );
        assert_eq!(
            read(k.as_mut(), 0, &["t"]),
            [Value::Str("0.0 6.5  1.02.0".into())],
            "{engine}"
        );
    }
}

/// A variadic library node is a function (module_system.md §8). By name
/// it takes the shape of the type it is passed to: under `fn(f64, f64)
/// -> f64` it is the function of the type's parameters, its first
/// arguments in order, and under `fn(...) -> T` the function of any
/// arguments, a call of it the node's call with the call's arguments,
/// constants included (`printf`'s format). A partial application of
/// one has its holes as any node's; an overloaded node whose holes a
/// variadic type leaves untyped builds the form of each call's
/// arguments. Passed on from `fn(...) -> T` to a type of fixed
/// parameters, a `fold`'s step included, it takes that type's shape.
#[test]
fn a_variadic_node_is_passed_as_a_function() {
    let src = "input cycle: u64
two(f: fn(f64, f64) -> f64, a: f64, b: f64) -> (y: f64) := { y := f(a, b) }
three(f: fn(u64, u64, u64) -> u64, x: u64) -> (y: u64) := { y := f(x, 7, x * 2) }
any(f: fn(...) -> f64, a: f64) -> (y: f64) := { y := f(a, 1.5, a) }
label(f: fn(...) -> str, x: u64) -> (s: str) := { s := f(\"{}-{}\", x, x + 1) }
tag(f: fn(str, u64) -> str, x: u64) -> (s: str) := { s := f(\"<{}>\", x) }
on(g: fn(...) -> f64, a: f64) -> (y: f64) := { y := two(g, a, 0.5) + fold(for i in 0..4, g, a) }
v := cycle as f64
by_fixed := two(sum, v, 2.0)
by_max := three(max, cycle)
by_any := any(min, v)
by_format := label(printf, cycle)
by_format_fixed := tag(printf, cycle)
holes := two(sum(_, _), v, 0.25)
holes_any := any(product(_, _, _), v)
passed_on := on(sum, v)
partial_on := on(max(_, _), v)
folded := fold(for i in 0..5, sum, v)
";
    let inlined = "input cycle: u64
v := cycle as f64
by_fixed := sum(v, 2.0)
by_max := max(cycle, 7, cycle * 2)
by_any := min(v, 1.5, v)
by_format := printf(\"{}-{}\", cycle, cycle + 1)
by_format_fixed := printf(\"<{}>\", cycle)
holes := sum(v, 0.25)
holes_any := product(v, 1.5, v)
passed_on := sum(v, 0.5) + sum(sum(sum(sum(v, 0.0), 1.0), 2.0), 3.0)
partial_on := max(v, 0.5) + max(max(max(max(v, 0.0), 1.0), 2.0), 3.0)
folded := sum(sum(sum(sum(sum(v, 0.0), 1.0), 2.0), 3.0), 4.0)
";
    let names = [
        "by_fixed",
        "by_max",
        "by_any",
        "by_format",
        "by_format_fixed",
        "holes",
        "holes_any",
        "passed_on",
        "partial_on",
        "folded",
    ];
    agrees_with_inlined(src, inlined, &names);
    let mut k = kernel(src, Engine::default());
    assert_eq!(
        read(
            k.as_mut(),
            3,
            &["by_fixed", "by_max", "by_format", "folded"]
        ),
        [
            Value::F64(5.0),
            Value::U64(7),
            Value::Str("3-4".into()),
            Value::F64(13.0)
        ]
    );
}

/// `fn() -> T` takes a function of no parameters, passed by name: a
/// module with none, `welford_init` among them, and a node with no wire,
/// each called `g()`, passed on, and taken by `fn(...) -> T` too
/// (module_system.md §8, type_system.md §9).
#[test]
fn a_function_of_no_parameters_is_passed_and_called() {
    let src = "input cycle: u64
type Make := fn() -> f64
call(g: Make, x: f64) -> (y: f64) := { y := g() * x }
start(g: fn() -> Welford, x: f64) -> (m: f64) := { m := welford_step(g(), x).mean }
pass(g: fn() -> f64, x: f64) -> (y: f64) := { y := call(g, x) + call(g: g, x: 1.0) }
any(g: fn(...) -> f64) -> (y: f64) := { y := g() + 1.0 }
id(g: fn() -> u64) -> (t: u64) := { t := g() }
half() -> (h: f64) := { h := 0.5 }
v := cycle as f64
a := call(half, v)
m := start(welford_init, v)
p := pass(half, v)
y := any(half)
t := id(thread_id)
";
    let inlined = "input cycle: u64
v := cycle as f64
a := 0.5 * v
m := v
p := 0.5 * v + 0.5 * 1.0
y := 0.5 + 1.0
t := thread_id()
";
    agrees_with_inlined(src, inlined, &["a", "m", "p", "y", "t"]);
    let mut k = kernel(src, Engine::default());
    assert_eq!(
        read(k.as_mut(), 4, &["a", "m", "p", "y"]),
        [
            Value::F64(2.0),
            Value::F64(4.0),
            Value::F64(2.5),
            Value::F64(1.5)
        ]
    );
}

/// A hole may leave a library node's constant open (module_system.md
/// §8): `hash_range(_, _)` is `fn(u64, u64) -> u64`, and the value a
/// call of it passes for `max` is the constant the node is built with,
/// a literal, a module's parameter that is one, or a value fixed when
/// the kernel is initialized. It holds through an alias, a function
/// passed on, a `fold`'s step and map that call it, and a state
/// constant (`shuffle`'s `size`).
#[test]
fn a_hole_leaves_a_nodes_constant_open() {
    let src = "input cycle: u64
extern length: u64 = 1000
const n := length
apply2(f: fn(u64, u64) -> u64, x: u64, k: u64) -> (y: u64) := { y := f(x, k) }
fixed(f: fn(u64, u64) -> u64, x: u64) -> (y: u64) := { y := f(x, 100) }
on(f: fn(u64, u64) -> u64, x: u64) -> (y: u64) := { y := fixed(f, x) + apply2(f: f, x: x, k: 7) }
mix(f: fn(u64, u64) -> u64, acc: u64, i: u64) -> (y: u64) := { y := acc + f(i, 100) }
at50(f: fn(u64, u64) -> u64, i: u64) -> (y: u64) := { y := f(i, 50) }
by_name(f: fn(u64, u64) -> u64, x: u64) -> (y: u64) := { y := f(bound: 9, input: x) }
a := apply2(hash_range(_, _), cycle, 100)
b := apply2(hash_range(_, _), cycle, n)
c := apply2(pcg(_, seed: _), cycle, 42)
d := by_name(hash_range(input: _, max: _ as bound), cycle)
e := on(hash_range(_, _), cycle)
g := fold(for i in 0..4, mix(hash_range(_, _), _, _), cycle)
h := fold(for i in 0..3, u64_add(_, _), 0, map: at50(hash_range(_, _), _))
s := apply2(shuffle(_, size: _), cycle, n)
";
    let inlined = "input cycle: u64
extern length: u64 = 1000
const n := length
a := hash_range(cycle, 100)
b := hash_range(cycle, n)
c := pcg(cycle, seed: 42)
d := hash_range(cycle, 9)
e := hash_range(cycle, 100) + hash_range(cycle, 7)
g := cycle + hash_range(0, 100) + hash_range(1, 100) + hash_range(2, 100) + hash_range(3, 100)
h := hash_range(0, 50) + hash_range(1, 50) + hash_range(2, 50)
s := shuffle(cycle, size: n)
";
    agrees_with_inlined(src, inlined, &["a", "b", "c", "d", "e", "g", "h", "s"]);
    // The late constant is the length the host sets, the kernel
    // initialized again.
    for engine in engines() {
        let mut k = kernel(src, engine);
        k.set_input("length", Value::U64(10)).unwrap();
        k.init().unwrap();
        let mut by_hand = kernel(inlined, engine);
        by_hand.set_input("length", Value::U64(10)).unwrap();
        by_hand.init().unwrap();
        for cycle in 0..6 {
            let got = read(k.as_mut(), cycle, &["b", "s"]);
            assert_eq!(got, read(by_hand.as_mut(), cycle, &["b", "s"]), "{engine}");
            assert!(
                got.iter().all(|v| matches!(v, Value::U64(x) if *x < 10)),
                "{engine}: {got:?}"
            );
        }
    }
}

/// What the three relaxed forms still refuse, by the exact text, on
/// every engine: a value computed per cycle into a constant a hole left
/// open; a `fold` that fills an open constant with a tuple's element or
/// its accumulator; a hole on a list constant; a variadic node whose
/// answer does not reach the variadic type's result, or whose
/// parameters a fixed type's do not reach; and a function of no
/// parameters against a type of some, and the reverse.
#[test]
fn the_relaxed_forms_refuse_what_they_cannot_take() {
    let head = "input cycle: u64
apply2(f: fn(u64, u64) -> u64, x: u64, k: u64) -> (y: u64) := { y := f(x, k) }
";
    assert_eq!(
        refused_on_every_engine(&format!(
            "{head}a := apply2(hash_range(_, _), cycle, cycle)\n"
        )),
        "line 3, col 38: hash_range: max takes a value fixed for the kernel's life; `cycle` \
         reads the input `cycle`, which changes every cycle"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\na := fold(for i in 1..4, u64_add(_, _), 0, map: hash_range(7, _))\n"
        ),
        "line 2, col 6: `fold`: hash_range: max takes a value fixed for the kernel's life; its \
         map `hash_range(7, _)` leaves it open, and the fold fills it with the element `i`, \
         which changes every tuple (comprehension_forms.md §9.5.5)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\na := fold(for i in 1..4, hash_range(_, _), 5)\n"
        ),
        "line 2, col 6: `fold`: hash_range: max takes a value fixed for the kernel's life; its \
         step `hash_range(_, _)` leaves it open, and the fold fills it with the element `i`, \
         which changes every tuple (comprehension_forms.md §9.5.5)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\na := fold(for i in 1..4, hash_range(max: _, input: _), 5)\n"
        ),
        "line 2, col 6: `fold`: hash_range: max takes a value fixed for the kernel's life; its \
         step `hash_range` leaves it open, and the fold fills it with the accumulator, which \
         changes every tuple (comprehension_forms.md §9.5.5)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64
ap(f: fn(u64, vec_u64) -> u64, x: u64) -> (y: u64) := { y := f(x, [2, 3]) }
a := ap(mixed_radix(_, _), cycle)
"
        ),
        "line 3, col 9: `mixed_radix(_, _)`: the hole leaves the list constant `radixes` of \
         `mixed_radix` open, and a list constant is filled where the function is written; fill \
         it (module_system.md §8)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64
any(f: fn(...) -> u64, x: u64) -> (y: u64) := { y := f(\"{}\", x) }
a := any(printf, cycle)
"
        ),
        "line 2, col 54: `f` is the function parameter fn(...) -> u64 of `any`, bound to \
         `printf`, and `printf(\"{}\", cycle)` answers a str, which does not reach u64 \
         (module_system.md §8)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64
two(f: fn(str, str) -> f64, a: str) -> (y: f64) := { y := f(a, a) }
a := two(sum, \"x\")
"
        ),
        "line 3, col 10: module `two`: its parameter `f` is fn(str, str) -> f64, and `sum` is \
         fn(u64, u64) -> u64; a function argument takes the parameter's arguments in order, \
         each widening to its open parameter's type, and answers a result that widens to the \
         parameter's (module_system.md §8)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64
one(f: fn(f64) -> f64, a: f64) -> (y: f64) := { y := f(a) }
a := one(welford_init, 1.0)
"
        ),
        "line 3, col 10: module `one`: its parameter `f` is fn(f64) -> f64, and \
         `welford_init` is fn() -> {n: u64, mean: f64, m2: f64}; a function argument takes the \
         parameter's arguments in order, each widening to its open parameter's type, and \
         answers a result that widens to the parameter's (module_system.md §8)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64
none(g: fn() -> f64) -> (y: f64) := { y := g() }
a := none(f64_neg)
"
        ),
        "line 3, col 11: module `none`: its parameter `g` is fn() -> f64, and `f64_neg` is \
         fn(f64) -> f64; a function argument takes the parameter's arguments in order, each \
         widening to its open parameter's type, and answers a result that widens to the \
         parameter's (module_system.md §8)"
    );
}

/// A refusal of an inlined body names what the body writes: a call of a
/// function parameter is `g()`, a binding of the body is `t`, and a
/// body inlined in another's names its own; a member read of a call of
/// an unknown function is refused as the unknown function, with the
/// name it may be meant for. Before the fix each named the inlining's
/// names (`__f_w_0_g()`, `__f_0_t`, `.f_0_t`), and the member read
/// called the unknown call a u64.
#[test]
fn a_refusal_in_a_body_names_its_names_as_written() {
    let welford = |body: &str| {
        format!(
            "input cycle: u64\nf_w(g: fn() -> Welford, x: f64) -> (m: f64) := {{ {body} }}\n\
             f_m := f_w(welford_init, 1.0)\n"
        )
    };
    let unary = |body: &str| {
        format!(
            "input cycle: u64\nf(g: fn(f64) -> f64, x: f64) -> (m: f64) := {{ {body} }}\n\
             f_m := f(sin(_), 1.0)\n"
        )
    };
    let cases = [
        (
            welford("m := nosuch(g(), x).mean"),
            "unknown function: 'nosuch'\n\n\n  This function is not registered in the wiring \
             function library.\n  See the registered wiring functions for the available names.",
        ),
        (
            welford("m := nosuh(g(), x).mean"),
            "unknown function: 'nosuh'\n\n  Did you mean 'cos'?\n\n  This function is not \
             registered in the wiring function library.\n  See the registered wiring functions \
             for the available names.",
        ),
        (
            welford("m := g().nomem"),
            "`g().nomem` at line 2, col 58: `g()` has members `n`, `mean`, `m2`, and no member \
             `nomem`",
        ),
        (
            welford("m := g() + x"),
            "line 2, col 55: `g()` is a record with members `n`, `mean`, `m2`, and an operand of \
             `+` is one value; read one of its members, such as `g().n`",
        ),
        (
            welford("m := hash(g())"),
            "line 2, col 60: `g()` is a record with members `n`, `mean`, `m2`, and the parameter \
             `input` of `hash` takes one value; read one of its members, such as `g().n`",
        ),
        (
            welford("m := g(x).mean"),
            "line 2, col 55: `g` takes 0 arguments (none), and got 1; `g` is the function \
             parameter fn() -> {n: u64, mean: f64, m2: f64} of `f_w` (module_system.md §8)",
        ),
        (
            welford("m := g().mean + nowire"),
            "line 3, col 8: module `f_w` (line 2) reads `nowire`, which is neither one of its \
             parameters nor a binding of its body; a module reads only what its call passes it: \
             declare `nowire` a parameter and pass it",
        ),
        (
            welford("t := g()\n m := t.nomem"),
            "`t.nomem` at line 3, col 7: `t` has members `n`, `mean`, `m2`, and no member `nomem`",
        ),
        (
            welford("t := g()\n m := hash(t)"),
            "line 3, col 12: `t` is a record with members `n`, `mean`, `m2`, and the parameter \
             `input` of `hash` takes one value; read one of its members, such as `t.n`",
        ),
        (
            unary("m := g(x).foo"),
            "`g(1.0).foo` at line 2, col 56: `g(1.0)` is a f64, not a record, so it has no member \
             `foo`",
        ),
        (
            unary("m := g(x) & 1"),
            "type mismatch: cannot connect f64 output to u64 input\n\n  `sin(…)` at line 2, col \
             52  ──(f64)──▶  input 0 of `(g(1.0) & 1)` at line 2, col 52, which expects u64\n\n",
        ),
        (
            "input cycle: u64\nh(g: fn() -> Welford) -> (m: f64) := { m := g().nomem }\n\
             f(g: fn() -> Welford) -> (m: f64) := { m := h(g) }\nf_m := f(welford_init)\n"
                .to_string(),
            "`g().nomem` at line 2, col 48: `g()` has members `n`, `mean`, `m2`, and no member \
             `nomem`",
        ),
    ];
    for (src, want) in cases {
        let got = refused_on_every_engine(&src);
        assert_eq!(got, want, "{src}");
    }
}

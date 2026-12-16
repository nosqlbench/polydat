// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A reader that writes a value as text or JSON sees a narrow float as
//! the number it holds, written as the shortest text that reads back as
//! it at its own width (type_system.md §2.3, §3.5).
//!
//! `f32` and `f16` have no `Value` variant: a wire of either carries
//! its bit pattern in a `Value::U64`. The text and JSON readers (string
//! interpolation, `printf`, `to_json`, `json_array`, `json_text`, the
//! binary's emitted row) read each value by the type of the wire that
//! feeds it, and a tile reads each hole through a wire of the hole's
//! own type, so none of them takes the pattern for an integer. Each
//! reader of an `f32` or `f16` wire here is compared with the same
//! reader of an `f64` wire holding the number the narrow float's
//! shortest text names (`0.1` for the `f32` nearest 0.1), on every
//! engine in every provenance mode, and the passthrough `v := x` still
//! pulls the bit pattern its declared type documents. `type_of` and
//! `debug_repr` read the wire by the type it declares: `type_of` names
//! `f32`, and `debug_repr` writes the number under that name,
//! `F32(1.5)`.
//!
//! A comprehension's source and predicate read a scope's names outside
//! the graph, through a `Lookup`, and read a narrow float as its number
//! too, whichever scope answers.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::interp::Lookup as _;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// Every engine in every provenance mode. A mode an engine does not
/// have is refused at the build, and the tests skip it.
fn engines() -> Vec<Engine> {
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
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// `src` on `engine`, or `None` for a mode the engine does not have.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    let options = CompileOptions::default().engine(engine);
    match compile(src, &options) {
        Ok(k) => Some(k),
        Err(KernelError::Refused { .. })
            if !matches!(
                engine,
                Engine::Interpreter(_)
                    | Engine::Closures(Provenance::Raw)
                    | Engine::Native(Provenance::Raw)
                    | Engine::PureNative(Provenance::Raw)
            ) =>
        {
            None
        }
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

/// A program of every text and JSON reader over the narrow wire `x` of
/// type `ty`, each beside the same reader over `w`, an `f64` wire that
/// holds the number `x`'s shortest text names. A reader of `x` is named
/// `<reader>`, of `w` `<reader>_w`. A `.N` hole writes a float's exact
/// value, and is held by [`a_precision_hole_writes_the_exact_value`].
fn program(ty: &str) -> String {
    format!(
        "input cycle: u64\n\
         extern x: {ty}\n\
         extern w: f64\n\
         v := x\n\
         s := \"{{x}}\"\n\
         s_w := \"{{w}}\"\n\
         p := printf(\"<{{}}|{{}}>\", x, x)\n\
         p_w := printf(\"<{{}}|{{}}>\", w, w)\n\
         j := to_json(x)\n\
         j_w := to_json(w)\n\
         ja := json_array(x, x)\n\
         ja_w := json_array(w, w)\n\
         jt := json_text(x)\n\
         jt_w := json_text(w)\n\
         t := type_of(x)\n\
         t_w := type_of(w)\n\
         d := debug_repr(x)\n\
         d_w := debug_repr(w)\n\
         tile tj : json := {{ \"v\": ${{x}}, \"d\": ${{x: {ty}}}, \"q\": \"${{x}}\", \"a\": [${{x}}] }}\n\
         tile tj_w : json := {{ \"v\": ${{w}}, \"d\": ${{w: f64}}, \"q\": \"${{w}}\", \"a\": [${{w}}] }}\n\
         tile tt := \"v=${{x}} d=${{x: {ty}}}\"\n\
         tile tt_w := \"v=${{w}} d=${{w: f64}}\"\n\
         tile tc : csv := \"${{x}},${{x: {ty}}}\"\n\
         tile tc_w : csv := \"${{w}},${{w: f64}}\"\n"
    )
}

/// The text and JSON readers [`program`] pairs, by the name of the
/// narrow one. `t` and `d`, `type_of` and `debug_repr`, read by the declared
/// type and are held apart.
const READERS: &[&str] = &["s", "p", "j", "ja", "jt", "tj", "tt", "tc"];

/// What `debug_repr` writes of a value of the narrow float type `ty`
/// whose shortest text names `wide`: that text, under the type's name.
fn debug_text(ty: &str, wide: f64) -> String {
    format!(
        "{}({})",
        ty.to_uppercase(),
        Value::F64(wide).to_display_string()
    )
}

/// The `f64` the shortest text of the narrow float of type `ty` with
/// bit pattern `bits` names: `0.1` for the `f32` nearest 0.1. `exact`
/// is its number, which a non-finite float is.
fn decimal(ty: &str, bits: u64, exact: f64) -> f64 {
    use polydat::library::support::float_text;
    match ty {
        "f32" => float_text::f32_decimal(f32::from_bits(bits as u32)),
        "f16" => float_text::f16_decimal(half::f16::from_bits(bits as u16)),
        _ => exact,
    }
}

/// Whether two values read the same; two `NaN`s do.
fn same(a: &Value, b: &Value) -> bool {
    a == b || format!("{a:?}") == format!("{b:?}")
}

/// One narrow float: its type, and the bit patterns to read with the
/// number each holds.
fn cases() -> Vec<(&'static str, Vec<(u64, f64)>)> {
    let f32_case = |x: f32| (u64::from(x.to_bits()), f64::from(x));
    let f16_case = |x: f64| {
        let h = half::f16::from_f64(x);
        (u64::from(h.to_bits()), h.to_f64())
    };
    vec![
        (
            "f32",
            vec![
                f32_case(1.5),
                // No exact short decimal: the f64 holding it prints
                // every digit the widening keeps, and the f32 is
                // written `0.1`.
                f32_case(0.1),
                f32_case(-2.75),
                f32_case(-0.0),
                f32_case(f32::MAX),
                f32_case(f32::from_bits(1)),
                f32_case(f32::INFINITY),
                f32_case(f32::NEG_INFINITY),
                f32_case(f32::NAN),
            ],
        ),
        (
            "f16",
            vec![
                f16_case(2.0),
                f16_case(0.1),
                f16_case(-3.5),
                f16_case(65504.0),
                f16_case(f64::INFINITY),
                f16_case(f64::NEG_INFINITY),
                f16_case(f64::NAN),
            ],
        ),
    ]
}

/// Every untyped reader of an `f32` or `f16` reads what it reads of the
/// `f64` that holds the same number, on every engine, and the reference
/// engine's answers are every engine's. The passthrough keeps the
/// narrow type's bit pattern, `type_of` names the narrow type and
/// `debug_repr` writes the number under its name.
#[test]
fn an_untyped_reader_reads_a_narrow_float_as_its_number() {
    for (ty, values) in cases() {
        let src = program(ty);
        for &(bits, exact) in &values {
            // The number the narrow float's shortest text names.
            let wide = decimal(ty, bits, exact);
            let mut reference: Option<Vec<Value>> = None;
            for engine in engines() {
                let Some(mut k) = build(&src, engine) else {
                    continue;
                };
                k.set_input("x", Value::U64(bits)).expect("a bit pattern");
                k.set_input("w", Value::F64(wide)).expect("an f64");
                let tag = format!("{ty} {wide:?} on {engine}");
                assert_eq!(k.pull("v"), Value::U64(bits), "{tag}: the passthrough");
                let mut got = Vec::new();
                for r in READERS {
                    let narrow = k.pull(r);
                    let widened = k.pull(&format!("{r}_w"));
                    assert!(
                        same(&narrow, &widened),
                        "{tag}: `{r}` read {narrow:?} of the {ty}, {widened:?} of the f64"
                    );
                    got.push(narrow);
                }
                assert_eq!(k.pull("t"), Value::Str(ty.into()), "{tag}");
                assert_eq!(k.pull("t_w"), Value::Str("f64".into()), "{tag}");
                let d = k.pull("d");
                assert_eq!(d, Value::Str(debug_text(ty, wide).into()), "{tag}");
                got.push(d);
                match &reference {
                    None => reference = Some(got),
                    Some(want) => assert!(
                        want.iter().zip(&got).all(|(a, b)| same(a, b)),
                        "{tag}: {got:?}, the reference read {want:?}"
                    ),
                }
            }
        }
    }
}

/// A tile hole under a `.N` precision writes the narrow float's exact
/// value to `N` places, as a `printf` `{:.N}` does: the precision asks
/// for digits the shortest text does not have.
#[test]
fn a_precision_hole_writes_the_exact_value() {
    let src = "input cycle: u64\nextern x: f32 = 0.3\n\
               tile t := \"${x|.10} ${x}\"\n\
               p := printf(\"{:.10} {}\", x, x)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        assert_eq!(k.pull("t").as_str(), "0.3000000119 0.3", "{engine}");
        assert_eq!(k.pull("p").as_str(), "0.3000000119 0.3", "{engine}");
    }
}

/// The readers' text of a few values, stated: the number, never the
/// integer its bit pattern is, and at the narrow float's own width.
#[test]
fn a_text_reader_writes_the_number() {
    let src = program("f32");
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.set_input("x", Value::U64(u64::from((-1.5f32).to_bits())))
            .expect("a bit pattern");
        k.set_input("w", Value::F64(-1.5)).expect("an f64");
        let text = |k: &mut Box<dyn Kernel>, name: &str| k.pull(name).to_display_string();
        assert_eq!(text(&mut k, "s"), "-1.5", "{engine}");
        assert_eq!(text(&mut k, "p"), "<-1.5|-1.5>", "{engine}");
        assert_eq!(text(&mut k, "j"), "-1.5", "{engine}");
        assert_eq!(text(&mut k, "ja"), "[-1.5,-1.5]", "{engine}");
        assert_eq!(
            text(&mut k, "tj"),
            r#"{ "v": -1.5, "d": -1.5, "q": "-1.5", "a": [-1.5] }"#,
            "{engine}"
        );
        assert_eq!(text(&mut k, "tt"), "v=-1.5 d=-1.5", "{engine}");
        assert_eq!(text(&mut k, "tc"), "-1.5,-1.5", "{engine}");
        k.set_input("x", Value::U64(u64::from(0.1f32.to_bits())))
            .expect("a bit pattern");
        assert_eq!(text(&mut k, "s"), "0.1", "{engine}");
        assert_eq!(text(&mut k, "p"), "<0.1|0.1>", "{engine}");
        assert_eq!(text(&mut k, "j"), "0.1", "{engine}");
        assert_eq!(text(&mut k, "ja"), "[0.1,0.1]", "{engine}");
        assert_eq!(text(&mut k, "jt"), "0.1", "{engine}");
        assert_eq!(
            text(&mut k, "tj"),
            r#"{ "v": 0.1, "d": 0.1, "q": "0.1", "a": [0.1] }"#,
            "{engine}"
        );
        assert_eq!(text(&mut k, "tt"), "v=0.1 d=0.1", "{engine}");
        assert_eq!(text(&mut k, "tc"), "0.1,0.1", "{engine}");
    }
    let src = program("f16");
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.set_input(
            "x",
            Value::U64(u64::from(half::f16::from_f64(0.25).to_bits())),
        )
        .expect("a bit pattern");
        k.set_input("w", Value::F64(0.25)).expect("an f64");
        assert_eq!(k.pull("s").to_display_string(), "0.25", "{engine}");
        assert_eq!(k.pull("j").to_display_string(), "0.25", "{engine}");
        // The `f16` nearest 0.1 holds 0.0999755859375.
        k.set_input(
            "x",
            Value::U64(u64::from(half::f16::from_f64(0.1).to_bits())),
        )
        .expect("a bit pattern");
        assert_eq!(k.pull("s").to_display_string(), "0.1", "{engine}");
        assert_eq!(k.pull("j").to_display_string(), "0.1", "{engine}");
    }
}

/// A narrow float with no value is `None` to every text and JSON reader,
/// as an `f64` with none is. Pure native carries no `None` and is not
/// asked.
#[test]
fn an_untyped_reader_of_an_unset_narrow_float_reads_none_as_for_f64() {
    for ty in ["f32", "f16"] {
        let src = program(ty);
        for engine in engines() {
            if matches!(engine, Engine::PureNative(_)) {
                continue;
            }
            let Some(mut k) = build(&src, engine) else {
                continue;
            };
            k.put_coordinates(&[0]);
            assert_eq!(k.pull("v"), Value::None, "{ty} on {engine}");
            for r in READERS {
                let narrow = k.pull(r);
                let widened = k.pull(&format!("{r}_w"));
                assert!(
                    same(&narrow, &widened),
                    "{ty} on {engine}: `{r}` read {narrow:?} of the unset {ty}, \
                     {widened:?} of the unset f64"
                );
            }
            assert_eq!(k.pull("t"), Value::Str(ty.into()), "{ty} on {engine}");
            assert_eq!(k.pull("d"), Value::Str("None".into()), "{ty} on {engine}");
        }
    }
}

/// A `dyn` port holds a value known by its variant, so an `f32` that
/// enters one is the `f64` holding its number, and a reader of the
/// `dyn` wire reads that number. A passthrough of a typed port stays
/// `f32`, and `type_of` names it so.
#[test]
fn a_narrow_float_entering_a_dyn_port_is_its_number() {
    let src = "input cycle: u64\n\
               extern x: f32 = 1.5\n\
               extern d: dyn = 0\n\
               y := default_or(d, x)\n\
               z := identity(x)\n\
               tz := type_of(z)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_input("d", Value::None).expect("a dyn takes None");
        if matches!(engine, Engine::PureNative(_)) {
            // Pure native refuses a read of a `None`; the typed half is
            // still asked.
        } else {
            assert_eq!(k.pull("y"), Value::F64(1.5), "{engine}");
        }
        assert_eq!(
            k.pull("z"),
            Value::U64(u64::from(1.5f32.to_bits())),
            "{engine}"
        );
        assert_eq!(k.pull("tz"), Value::Str("f32".into()), "{engine}");
    }
}

/// No text or JSON reader widens the narrow wire it reads: every reader
/// of `x` in [`program`] reads it by its declared type, so `x` is never
/// widened. A tile reads each hole through a wire of the hole's own,
/// typed as the hole, which its render reads through the exact widening
/// and narrows back; that widening is placed once per hole wire.
#[test]
fn no_text_reader_widens_the_narrow_wire_it_reads() {
    use polydat::dsl::compile::compile_interpreter_logged;
    use polydat::dsl::events::{CompileEvent, CompileEventLog};
    let mut log = CompileEventLog::new();
    compile_interpreter_logged(&program("f32"), &CompileOptions::default(), &mut log)
        .expect("compiles");
    let widenings: Vec<String> = log
        .events()
        .iter()
        .filter_map(|e| match e {
            CompileEvent::TypeWidening { from, to, context } if *from == "f32" && *to == "f64" => {
                Some(context.clone())
            }
            _ => None,
        })
        .collect();
    let of_x = widenings.iter().filter(|c| c.starts_with("x → ")).count();
    assert_eq!(of_x, 0, "{widenings:?}");
    let mut wires: Vec<&str> = widenings
        .iter()
        .map(|c| c.split(" → ").next().unwrap_or_default())
        .collect();
    let all = wires.len();
    wires.sort_unstable();
    wires.dedup();
    assert_eq!(wires.len(), all, "a wire widened twice: {widenings:?}");
}

/// The reads of a scope's wire, as `{v}`: a predicate comparing it, a
/// predicate reading its truth, one passing it to a call, and a source
/// that is the wire.
const SCOPE_READS: &[(&str, Option<&str>)] = &[
    ("k in 1, 2, 3", Some("{v} > 1")),
    ("k in 1, 2, 3", Some("{v}")),
    ("k in 1, 2, 3", Some("f64_add({v}, 0.5) > 2")),
    ("k in {v}", None),
];

/// A scope of `x`, a narrow float of type `ty`, and `w`, the `f64` that
/// holds its number, with a traversal of each of [`SCOPE_READS`] over
/// `x` and then over `w`, in that order.
fn scope_program(ty: &str) -> String {
    let mut src = format!("input cycle: u64\nextern x: {ty}\nextern w: f64\n");
    for (i, (clause, predicate)) in SCOPE_READS.iter().enumerate() {
        for name in ["x", "w"] {
            let placeholder = format!("{{{name}}}");
            let clause = clause.replace("{v}", &placeholder);
            let filter = predicate
                .map(|p| format!(" where {}", p.replace("{v}", &placeholder)))
                .unwrap_or_default();
            src.push_str(&format!(
                "for {clause}{filter} {{\n    o{i}{name} := k\n}}\n"
            ));
        }
    }
    src
}

/// `clause` filtered by `predicate`, with `{v}` the wire `name`, as the
/// `for` lowering hands a comprehension to an evaluator: flattened and
/// validated.
fn scope_read(
    clause: &str,
    predicate: Option<&str>,
    name: &str,
) -> polydat::iteration::comprehension::validate::Validated {
    use polydat::iteration::comprehension::ast::Comprehension;
    use polydat::iteration::comprehension::source::{LiteralValue, Source};
    let placeholder = format!("{{{name}}}");
    let source = if clause.contains("{v}") {
        Source::Generator {
            expr: placeholder.clone(),
            cardinality_hint: None,
        }
    } else {
        Source::Literal {
            values: (1..=3).map(LiteralValue::Int).collect(),
        }
    };
    let mut ast = Comprehension::clause("k", source);
    if let Some(p) = predicate {
        ast = Comprehension::filter(ast, p.replace("{v}", &placeholder));
    }
    let flat = polydat::iteration::comprehension::flatten::flatten_static_sources(
        &ast,
        &polydat::kernel::interp::NoScope::new(),
    )
    .expect("a literal source flattens");
    polydat::iteration::comprehension::validate::validate(
        &flat,
        polydat::iteration::comprehension::validate::Mode::Permissive,
    )
    .unwrap_or_else(|e| panic!("{ast:?}: {e}"))
}

/// The values of `k` a comprehension's tuples bind, evaluated in `scope`.
fn bound(
    comprehension: &polydat::iteration::comprehension::validate::Validated,
    scope: &dyn polydat::kernel::interp::Lookup,
) -> Vec<Value> {
    polydat::iteration::comprehension::runtime::evaluate_indexed(comprehension, scope)
        .expect("evaluates")
        .to_vec()
        .into_iter()
        .map(|tuple| {
            tuple
                .into_iter()
                .find(|(n, _)| n == "k")
                .map(|(_, v)| v)
                .expect("binds k")
        })
        .collect()
}

/// A host's own scope: each name with the value its kernel holds and the
/// type the kernel declares for it, as a host that keeps a kernel's
/// values beside names of its own would answer.
struct HostScope {
    names: Vec<(String, Value, polydat::ast::PortType)>,
    ledger: std::sync::Arc<polydat::kernel::CompileLedger>,
}

impl HostScope {
    fn of(kernel: &dyn Kernel) -> Self {
        let names = ["x", "w"]
            .into_iter()
            .map(|name| {
                (
                    name.to_string(),
                    kernel.input_value(name).expect("an input"),
                    kernel.input_port_type(name).expect("a declared type"),
                )
            })
            .collect();
        Self {
            names,
            ledger: kernel.ledger().clone(),
        }
    }
}

impl polydat::kernel::interp::Lookup for HostScope {
    fn lookup_declared(&self, name: &str) -> Option<polydat::derive_support::DeclaredValue> {
        self.names
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(_, v, ty)| polydat::derive_support::DeclaredValue::new(v.clone(), *ty))
    }
    fn ledger(&self) -> &std::sync::Arc<polydat::kernel::CompileLedger> {
        &self.ledger
    }
}

/// A comprehension's predicate or source that reads an `f32` or `f16`
/// of its scope reads the number it holds, as it reads the `f64`
/// holding the same number, through every scope it can be read in: a
/// traversal the kernel opens, and a host's evaluation through
/// `KernelLookup` over the kernel, through the interpreter kernel
/// itself, and through a scope of the host's own. On every engine in
/// every provenance mode. A narrow float read as its bit pattern passes
/// `{v} > 1` for every positive number, and `{v}` for `-0.0`.
#[test]
fn a_scope_s_narrow_float_reads_as_its_number_through_every_lookup() {
    use polydat::kernel::interp::{KernelLookup, Lookup};
    for (ty, values) in cases() {
        let src = scope_program(ty);
        let reads: Vec<_> = SCOPE_READS
            .iter()
            .map(|(clause, predicate)| {
                (
                    scope_read(clause, *predicate, "x"),
                    scope_read(clause, *predicate, "w"),
                )
            })
            .collect();
        for &(bits, wide) in &values {
            let write = |k: &mut dyn Kernel| {
                k.set_input("x", Value::U64(bits)).expect("a bit pattern");
                k.set_input("w", Value::F64(wide)).expect("an f64");
            };
            // The interpreter kernel is a scope itself.
            let mut interpreter =
                polydat::dsl::compile_interpreter(&src, &polydat::dsl::CompileOptions::default())
                    .expect("builds");
            write(&mut interpreter);
            for engine in engines() {
                let Some(mut k) = build(&src, engine) else {
                    continue;
                };
                write(k.as_mut());
                let host = HostScope::of(k.as_ref());
                // A call's argument is bound to the value, never written
                // into the expression as text, so an infinity and a NaN
                // reach `f64_add` as every other number does.
                for (i, (clause, predicate)) in SCOPE_READS.iter().enumerate() {
                    let tag = format!("{ty} {wide:?} on {engine}: {clause} where {predicate:?}");
                    // The kernel's own traversal of each wire.
                    let mut activations = |index: usize| {
                        let mut stream = k.traverse(index).expect("opens");
                        let mut n = 0;
                        while stream.advance().expect("advances").is_some() {
                            n += 1;
                        }
                        n
                    };
                    let (narrow, widened) = (activations(2 * i), activations(2 * i + 1));
                    assert_eq!(narrow, widened, "{tag}: traversal");
                    // A host's evaluation of the same comprehensions.
                    let (over_x, over_w) = &reads[i];
                    let lookup = KernelLookup::new(k.as_ref());
                    let scopes: [(&str, &dyn Lookup); 3] = [
                        ("KernelLookup", &lookup),
                        ("the interpreter kernel", &interpreter),
                        ("a host's scope", &host),
                    ];
                    for (what, scope) in scopes {
                        let (narrow, widened) = (bound(over_x, scope), bound(over_w, scope));
                        assert!(
                            narrow.len() == widened.len()
                                && narrow.iter().zip(&widened).all(|(a, b)| same(a, b)),
                            "{tag} through {what}: {narrow:?} of the {ty}, {widened:?} of the f64"
                        );
                    }
                }
            }
        }
    }
}

/// The reads of [`a_scope_s_narrow_float_reads_as_its_number_through_every_lookup`]
/// of a few values, stated: `{x} > 1` keeps every tuple for `1.5` and
/// none for `0.5` or `-0.0`, `{x}` keeps none for `-0.0`, `k in {x}`
/// binds the number, and `"<{x}>"` interpolates it.
#[test]
fn a_scope_s_narrow_float_is_compared_as_its_number() {
    use polydat::kernel::interp::KernelLookup;
    let src = scope_program("f32");
    let greater = scope_read("k in 1, 2, 3", Some("{v} > 1"), "x");
    let truth = scope_read("k in 1, 2, 3", Some("{v}"), "x");
    let held = scope_read("k in {v}", None, "x");
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        for (x, kept, true_kept) in [(1.5f32, 3, 3), (0.5, 0, 3), (-0.0, 0, 0)] {
            k.set_input("x", Value::U64(u64::from(x.to_bits())))
                .expect("a bit pattern");
            let scope = KernelLookup::new(k.as_ref());
            assert_eq!(bound(&greater, &scope).len(), kept, "{engine}: {x} > 1");
            assert_eq!(bound(&truth, &scope).len(), true_kept, "{engine}: {x}");
            assert_eq!(
                bound(&held, &scope),
                vec![Value::F64(f64::from(x))],
                "{engine}: k in {x}"
            );
            assert_eq!(
                scope.lookup("x"),
                Some(Value::F64(f64::from(x))),
                "{engine}"
            );
            assert_eq!(
                polydat::kernel::interp::interpolate_via_kernel("<{x}>", &scope).unwrap(),
                format!("<{}>", Value::F64(f64::from(x)).to_display_string()),
                "{engine}"
            );
        }
    }
}

/// A kernel's scope coordinates hold a narrow float as the number it
/// holds, as every untyped reader reads it: `ScopeCoord::vars` has the
/// `f64` of the number, not the bit pattern, and the path
/// `format_scope_coordinate_path` writes reads `w=1.5`, where the bit
/// pattern would read `w=1069547520`.
#[test]
fn a_narrow_float_scope_coordinate_is_its_number() {
    use polydat::kernel::format_scope_coordinate_path;
    for (ty, values) in cases() {
        let src = format!("input cycle: u64\nextern w: {ty}\nextern n: u64\n");
        for &(bits, wide) in &values {
            let mut k =
                polydat::dsl::compile_interpreter(&src, &polydat::dsl::CompileOptions::default())
                    .expect("builds");
            k.set_input("w", Value::U64(bits)).expect("a bit pattern");
            k.set_input("n", Value::U64(7)).expect("a u64");
            // What the binder does once a child's inputs are in.
            k.extend_scope_coordinates(&[]);
            let path = k.scope_coordinates();
            assert_eq!(path.len(), 1, "{ty} {wide:?}: {path:?}");
            let w = path[0].vars.get("w").expect("w is a coordinate");
            assert!(same(w, &Value::F64(wide)), "{ty} {wide:?}: {w:?}");
            assert_eq!(path[0].vars.get("n"), Some(&Value::U64(7)), "{ty}");
            assert_eq!(
                format_scope_coordinate_path(path),
                format!("(w={}, n=7)", Value::F64(wide).to_display_string()),
                "{ty} {wide:?}"
            );
        }
    }
}

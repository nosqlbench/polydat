// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! An untyped reader sees a narrow float as the number it holds
//! (type_system.md §2.3).
//!
//! `f32` and `f16` have no `Value` variant: a wire of either carries
//! its bit pattern in a `Value::U64`. A node that reads a value by its
//! variant alone (string interpolation, `printf`, `to_json`,
//! `json_array`, a tile hole, the binary's emitted row) would read that
//! pattern as an integer, so the assembler reads such a wire through
//! the catalog's exact widening to `f64`. Each reader of an `f32` or
//! `f16` wire here is compared with the same reader of an `f64` wire
//! holding the widened number, on every engine in every provenance
//! mode, and the passthrough `v := x` still pulls the bit pattern its
//! declared type documents. `type_of` and `debug_repr` read the wire
//! unwidened, by the type it declares: `type_of` names `f32`, and
//! `debug_repr` writes the number under that name, `F32(1.5)`.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile_polydat_kernel_with_options};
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
    let options = CompileOptions {
        engine,
        ..CompileOptions::default()
    };
    match compile_polydat_kernel_with_options(src, &options, None) {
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

/// A program of every untyped reader over the narrow wire `x` of type
/// `ty`, each beside the same reader over `w`, an `f64` wire that holds
/// `x` widened. A reader of `x` is named `<reader>`, of `w` `<reader>_w`.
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
         tile tt := \"v=${{x}} d=${{x: {ty}}} p=${{x|.3}}\"\n\
         tile tt_w := \"v=${{w}} d=${{w: f64}} p=${{w|.3}}\"\n\
         tile tc : csv := \"${{x}},${{x: {ty}}}\"\n\
         tile tc_w : csv := \"${{w}},${{w: f64}}\"\n"
    )
}

/// The untyped readers [`program`] pairs, by the name of the narrow
/// one. `t` and `d`, `type_of` and `debug_repr`, read by the declared
/// type and are held apart.
const READERS: &[&str] = &["s", "p", "j", "ja", "jt", "tj", "tt", "tc"];

/// What `debug_repr` writes of a value of the narrow float type `ty`
/// holding `wide`: the number as an `f64` holding it is written, under
/// the type's name.
fn debug_text(ty: &str, wide: f64) -> String {
    format!(
        "{}({})",
        ty.to_uppercase(),
        Value::F64(wide).to_display_string()
    )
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
                // every digit the widening keeps.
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
        for &(bits, wide) in &values {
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

/// The readers' text of a few values, stated: the number, never the
/// integer its bit pattern is.
#[test]
fn an_untyped_reader_writes_the_number() {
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
        assert_eq!(text(&mut k, "tt"), "v=-1.5 d=-1.5 p=-1.500", "{engine}");
        assert_eq!(text(&mut k, "tc"), "-1.5,-1.5", "{engine}");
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
    }
}

/// A narrow float with no value is `None` to every untyped reader, as
/// an `f64` with none is. Pure native carries no `None` and is not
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
            k.set_inputs(&[0]);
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

/// The widening is placed once per wire, however many untyped readers
/// the wire has: every reader of `x` in [`program`] reads it untyped but
/// the passthrough `v`, `type_of` and `debug_repr`, and `x` is widened
/// once.
/// (A tile reads each hole through a wire of the hole's own, which is
/// widened once in turn.)
#[test]
fn one_widening_serves_every_untyped_reader_of_a_wire() {
    use polydat::dsl::compile::compile_polydat_interpreter_with_log;
    use polydat::dsl::events::{CompileEvent, CompileEventLog};
    let mut log = CompileEventLog::new();
    compile_polydat_interpreter_with_log(&program("f32"), &mut log).expect("compiles");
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
    assert_eq!(of_x, 1, "{widenings:?}");
    let mut wires: Vec<&str> = widenings
        .iter()
        .map(|c| c.split(" → ").next().unwrap_or_default())
        .collect();
    let all = wires.len();
    wires.sort_unstable();
    wires.dedup();
    assert_eq!(wires.len(), all, "a wire widened twice: {widenings:?}");
}

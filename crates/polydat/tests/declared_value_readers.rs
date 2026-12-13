// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The diagnostic nodes read a value by the type its wire declares
//! (type_system.md §2.3).
//!
//! A value's `Value` variant is its carrier, which does not always
//! name its type: an `f32` or `f16` rides in `Value::U64` as its bit
//! pattern, a `u8` in `Value::U64`, an `i16` in `Value::I64`. `type_of`
//! and `debug_repr` take their argument as a `DeclaredValue`, so they
//! name and write the declared type; `inspect` and the `log_*` nodes,
//! passthroughs that hand the value on as it came, print it by its
//! declared type too. Each is held here on every engine in every
//! provenance mode.

use polydat::ast::{Bits128, RegLanes, Value};
use polydat::dsl::compile::{CompileOptions, compile};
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

/// Every declared scalar type, with a value of it as a host sets it.
fn scalars() -> Vec<(&'static str, Value)> {
    vec![
        ("u64", Value::U64(42)),
        ("i64", Value::I64(-42)),
        ("f64", Value::F64(1.5)),
        ("u32", Value::U64(7)),
        ("i32", Value::I64(-7)),
        ("u16", Value::U64(7)),
        ("i16", Value::I64(-7)),
        ("u8", Value::U64(7)),
        ("i8", Value::I64(-7)),
        ("f32", Value::U64(u64::from(1.5f32.to_bits()))),
        (
            "f16",
            Value::U64(u64::from(half::f16::from_f64(-0.25).to_bits())),
        ),
        ("bool", Value::Bool(true)),
        ("str", Value::Str("hi".into())),
    ]
}

/// The two-slot immediates, which every engine takes as externs, in
/// two slots of limbs: the 128-bit integers and a register under every
/// lane view. A register is a coordinate too, which
/// [`type_of_and_debug_repr_name_every_register_view`] reads.
fn wide_scalars() -> Vec<(&'static str, Value)> {
    let mut all = vec![
        ("u128", Value::U128(Bits128::from_u128(u128::MAX - 1))),
        ("i128", Value::I128(Bits128::from_i128(-5))),
    ];
    all.extend(
        register_views()
            .into_iter()
            .map(|(ty, lanes)| (ty, Value::Reg128(Bits128([1, 2]), lanes))),
    );
    all
}

/// Every register type, with its lane view.
fn register_views() -> Vec<(&'static str, RegLanes)> {
    vec![
        ("reg128", RegLanes::Raw),
        ("reg_i8x16", RegLanes::I8x16),
        ("reg_i16x8", RegLanes::I16x8),
        ("reg_i32x4", RegLanes::I32x4),
        ("reg_i64x2", RegLanes::I64x2),
        ("reg_f16x8", RegLanes::F16x8),
        ("reg_f32x4", RegLanes::F32x4),
        ("reg_f64x2", RegLanes::F64x2),
    ]
}

/// `type_of` names every register type by its lane view, and
/// `debug_repr` writes the word under that view, for a register
/// coordinate on every engine in every provenance mode.
#[test]
fn type_of_and_debug_repr_name_every_register_view() {
    for (ty, lanes) in register_views() {
        let src = format!(
            "input cycle: u64\ninput word: {ty}\n\
             t := type_of(word)\nd := debug_repr(word)\n"
        );
        for engine in engines() {
            let Some(mut k) = build(&src, engine) else {
                continue;
            };
            k.put_coordinates(&[0, 1, 2]);
            assert_eq!(k.pull("t"), Value::Str(ty.into()), "{ty} on {engine}");
            assert_eq!(
                k.pull("d"),
                Value::Str(format!("{:?}", Value::Reg128(Bits128([1, 2]), lanes)).into()),
                "{ty} on {engine}"
            );
        }
    }
}

/// The scalar types `engine` takes as externs, each with a value:
/// every one, on every engine.
fn scalars_on(_engine: Engine) -> Vec<(&'static str, Value)> {
    let mut all = scalars();
    all.extend(wide_scalars());
    all
}

/// An extern of every two-slot immediate type, with a default and
/// without, holds the value a host sets, its default, and `None` once
/// cleared, and an output reading it reads both limbs, on every engine
/// in every provenance mode, as the interpreter does. Pure native,
/// which carries no `None`, is not asked to pull an unset one
/// (engines.md §3.3).
#[test]
fn a_two_slot_extern_holds_both_limbs_on_every_engine() {
    let defaults = [
        (
            "u128",
            "18446744073709551615",
            Value::U128(Bits128::from_u128(u64::MAX.into())),
        ),
        ("i128", "-5", Value::I128(Bits128::from_i128(-5))),
    ];
    for engine in engines() {
        let mut src = String::from("input cycle: u64\n");
        for (ty, text, _) in &defaults {
            src.push_str(&format!("extern d_{ty}: {ty} = {text}\nw_{ty} := d_{ty}\n"));
        }
        for (ty, _) in wide_scalars() {
            src.push_str(&format!("extern x_{ty}: {ty}\nv_{ty} := x_{ty}\n"));
        }
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        for (ty, _, v) in &defaults {
            assert_eq!(k.pull(&format!("w_{ty}")), *v, "default {ty} on {engine}");
        }
        for (ty, v) in wide_scalars() {
            let name = format!("x_{ty}");
            let carries_none = !matches!(engine, Engine::PureNative(_));
            if carries_none {
                assert_eq!(
                    k.pull(&format!("v_{ty}")),
                    Value::None,
                    "unset {ty} on {engine}"
                );
            }
            k.set_input(&name, v.clone())
                .unwrap_or_else(|e| panic!("{engine}: {name}: {e:?}"));
            assert_eq!(k.input_value(&name), Some(v.clone()), "{ty} on {engine}");
            assert_eq!(k.pull(&format!("v_{ty}")), v, "{ty} on {engine}");
            if carries_none {
                k.set_input(&name, Value::None)
                    .unwrap_or_else(|e| panic!("{engine}: {name}: {e:?}"));
                assert_eq!(
                    k.pull(&format!("v_{ty}")),
                    Value::None,
                    "cleared {ty} on {engine}"
                );
            }
        }
    }
}

/// A program reading the extern `x_<ty>` of every type of
/// [`scalars_on`] `engine`: `t_<ty> := type_of(x_<ty>)`, `d_<ty> :=
/// debug_repr(x_<ty>)`, and the passthrough `v_<ty> := x_<ty>`.
fn readers_program(engine: Engine) -> String {
    let mut src = String::from("input cycle: u64\n");
    for (ty, _) in scalars_on(engine) {
        src.push_str(&format!(
            "extern x_{ty}: {ty}\n\
             t_{ty} := type_of(x_{ty})\n\
             d_{ty} := debug_repr(x_{ty})\n\
             v_{ty} := x_{ty}\n"
        ));
    }
    src
}

/// `type_of` names the declared type of every scalar type, whatever
/// carrier its value rides in, and `debug_repr` writes the value as
/// its declared type reads it: a narrow float as the number it holds
/// under its type's name, every other value as the `Debug` form of the
/// value the wire holds. On every engine in every provenance mode.
#[test]
fn type_of_and_debug_repr_read_every_scalar_by_its_declared_type() {
    for engine in engines() {
        let Some(mut k) = build(&readers_program(engine), engine) else {
            continue;
        };
        for (ty, v) in scalars_on(engine) {
            k.set_input(&format!("x_{ty}"), v)
                .unwrap_or_else(|e| panic!("{engine}: x_{ty}: {e:?}"));
        }
        for (ty, _) in scalars_on(engine) {
            assert_eq!(
                k.pull(&format!("t_{ty}")),
                Value::Str(ty.into()),
                "type_of an {ty} on {engine}"
            );
            let held = k.pull(&format!("v_{ty}"));
            let want = match ty {
                "f32" => "F32(1.5)".to_string(),
                "f16" => "F16(-0.25)".to_string(),
                _ => format!("{held:?}"),
            };
            assert_eq!(
                k.pull(&format!("d_{ty}")),
                Value::Str(want.into()),
                "debug_repr of an {ty} on {engine}"
            );
        }
    }
}

/// The text of a few `debug_repr` values, stated rather than derived
/// from the value the wire holds.
#[test]
fn debug_repr_writes_the_declared_value() {
    for engine in engines() {
        let Some(mut k) = build(&readers_program(engine), engine) else {
            continue;
        };
        for (ty, v) in scalars_on(engine) {
            k.set_input(&format!("x_{ty}"), v)
                .unwrap_or_else(|e| panic!("{engine}: x_{ty}: {e:?}"));
        }
        let text = |k: &mut Box<dyn Kernel>, name: &str| k.pull(name).to_display_string();
        assert_eq!(text(&mut k, "d_f32"), "F32(1.5)", "{engine}");
        assert_eq!(text(&mut k, "d_f16"), "F16(-0.25)", "{engine}");
        assert_eq!(text(&mut k, "d_f64"), "F64(1.5)", "{engine}");
        assert_eq!(text(&mut k, "d_u8"), "U64(7)", "{engine}");
        assert_eq!(text(&mut k, "d_i64"), "I64(-42)", "{engine}");
        assert_eq!(text(&mut k, "d_str"), "Str(\"hi\")", "{engine}");
    }
}

thread_local! {
    /// The `log_*` lines logged on this thread since the last
    /// [`take_logged`].
    static LOGGED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Route the audit log through a sink that keeps each `log_*` line on
/// the thread that logs it. Installed once for the process; nextest
/// runs each test in a process of its own.
fn capture_log() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        polydat::library::support::audit::set_log_fn(|_, msg| {
            if msg.starts_with("log_") {
                LOGGED.with(|l| l.borrow_mut().push(msg.to_string()));
            }
        });
    });
}

/// The `log_*` lines logged on this thread since the last call, sorted.
fn take_logged() -> Vec<String> {
    capture_log();
    let mut lines = LOGGED.with(|l| std::mem::take(&mut *l.borrow_mut()));
    lines.sort();
    lines
}

/// The values the `log_*` and `inspect` programs read: a declared
/// type, the value a host sets, its `log_*` text and its `inspect`
/// text.
fn logged_values() -> Vec<(&'static str, Value, &'static str, &'static str)> {
    vec![
        (
            "f32",
            Value::U64(u64::from(1.5f32.to_bits())),
            "1.5",
            "F32(1.5)",
        ),
        (
            "f16",
            Value::U64(u64::from(half::f16::from_f64(0.25).to_bits())),
            "0.25",
            "F16(0.25)",
        ),
        ("f64", Value::F64(1.5), "1.5", "F64(1.5)"),
        ("u8", Value::U64(7), "7", "U64(7)"),
        ("i64", Value::I64(-3), "-3", "I64(-3)"),
        ("str", Value::Str("hi".into()), "hi", "Str(\"hi\")"),
        (
            "json",
            Value::Json(std::sync::Arc::new(serde_json::json!({"a": 1}))),
            "{\"a\":1}",
            "Json(Object {\"a\": Number(1)})",
        ),
    ]
}

/// Every `log_*` node over the extern `x_<ty>` of every type of
/// [`logged_values`].
fn log_program() -> String {
    let mut src = String::from("input cycle: u64\n");
    for (ty, ..) in logged_values() {
        src.push_str(&format!("extern x_{ty}: {ty}\n"));
        for level in ["debug", "info", "warn", "error"] {
            src.push_str(&format!("l{level}_{ty} := log_{level}(x_{ty})\n"));
        }
    }
    src
}

/// Each `log_*` node writes its value as its declared type reads it,
/// an `f32` 1.5 as `1.5` as an `f64` 1.5 is written, and hands the
/// value on as it came. On every engine in every provenance mode.
#[test]
fn a_log_node_writes_the_value_by_its_declared_type() {
    let src = log_program();
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        for (ty, v, ..) in logged_values() {
            k.set_input(&format!("x_{ty}"), v)
                .unwrap_or_else(|e| panic!("{engine}: x_{ty}: {e:?}"));
        }
        take_logged();
        let mut want = Vec::new();
        for (ty, v, text, _) in logged_values() {
            for level in ["debug", "info", "warn", "error"] {
                assert_eq!(
                    k.pull(&format!("l{level}_{ty}")),
                    v,
                    "log_{level} hands an {ty} on as it came, on {engine}"
                );
                want.push(format!("log_{level}: {text}"));
            }
        }
        want.sort();
        want.dedup();
        let mut got = take_logged();
        got.dedup();
        assert_eq!(got, want, "{engine}");
    }
}

/// A `log_*` node over an unset narrow float writes what it writes
/// for an unset `f64`: `None` after its name (none_semantics.md, "Side
/// channels"). Pure native carries no `None` and is not asked.
#[test]
fn a_log_node_of_an_unset_narrow_float_writes_none_as_for_f64() {
    let src = "input cycle: u64\n\
               extern a: f32\n\
               extern b: f16\n\
               extern w: f64\n\
               la := log_info(a)\n\
               lb := log_info(b)\n\
               lw := log_info(w)\n";
    for engine in engines() {
        if matches!(engine, Engine::PureNative(_)) {
            continue;
        }
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        take_logged();
        for name in ["la", "lb", "lw"] {
            assert_eq!(k.pull(name), Value::None, "{name} on {engine}");
        }
        let mut got = take_logged();
        got.dedup();
        assert_eq!(got, vec!["log_info: None".to_string()], "{engine}");
    }
}

/// A side channel accepts `None` and writes it as absence, on every
/// engine that keeps one (none_semantics.md, "Side channels"): a log
/// node over an interpolation of an unset extern, which is `None` by
/// Rule 1, logs `None`, never the empty text an empty string logs, and
/// passes the `None` on; over the empty string it logs nothing after
/// its name. Once the extern has a value the line is its text.
#[test]
fn a_log_node_over_none_logs_none_and_passes_it_on() {
    let src = "input cycle: u64\n\
               extern e: u64\n\
               extern s: str = \"\"\n\
               w := log_warn(\"w {e}\")\n\
               x := log_error(format_u64(e))\n\
               y := log_info(s)\n";
    for engine in engines() {
        if matches!(engine, Engine::PureNative(_)) {
            continue;
        }
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        take_logged();
        for name in ["w", "x"] {
            assert_eq!(k.pull(name), Value::None, "{name} on {engine}");
        }
        assert_eq!(k.pull("y"), Value::Str("".into()), "{engine}");
        let mut got = take_logged();
        got.dedup();
        assert_eq!(
            got,
            vec![
                "log_error: None".to_string(),
                "log_info: ".to_string(),
                "log_warn: None".to_string()
            ],
            "{engine}"
        );
        k.set_input("e", Value::U64(7)).unwrap();
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("w"), Value::Str("w 7".into()), "{engine}");
        let mut got = take_logged();
        got.dedup();
        assert_eq!(got, vec!["log_warn: w 7".to_string()], "{engine}");
    }
}

/// A program file under the target directory's scratch space.
fn write_program(name: &str, contents: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("declared-value-readers-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("{name}.polydat"));
    std::fs::write(&path, contents).expect("the program is written");
    path
}

/// The `[inspect:...]` lines and `log_warn` lines the binary writes to
/// stderr for one cycle of `program` on `engine` in `provenance`
/// (`None` for the interpreter), sorted and deduplicated; `None` for a
/// mode the engine does not have, which the binary refuses.
fn binary_side_lines(
    program: &std::path::Path,
    engine: &str,
    provenance: Option<&str>,
) -> Option<Vec<String>> {
    let mut args = vec![
        "run".to_string(),
        program.to_str().expect("a UTF-8 path").to_string(),
        "--cycles".into(),
        "1".into(),
        "--engine".into(),
        engine.into(),
        "--emit".into(),
        "jsonl".into(),
    ];
    if let Some(p) = provenance {
        args.push("--provenance".into());
        args.push(p.into());
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_polydat"))
        .args(&args)
        .output()
        .expect("the polydat binary runs");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success()
        && provenance.is_some_and(|p| p != "raw")
        && stderr.contains("refuses this program")
    {
        return None;
    }
    assert!(out.status.success(), "{engine} {provenance:?}: {stderr}");
    let mut lines: Vec<String> = stderr
        .lines()
        .filter(|l| l.starts_with("[inspect:") || l.starts_with("Warn: log_warn:"))
        .map(str::to_string)
        .collect();
    lines.sort();
    lines.dedup();
    Some(lines)
}

/// Every engine of the binary in every provenance mode, as its
/// `--engine` and `--provenance` arguments.
fn binary_engines() -> Vec<(&'static str, Option<&'static str>)> {
    let mut all = vec![("interpreter", None)];
    let mut compiled = vec!["closures"];
    if cfg!(feature = "jit") {
        compiled.extend(["native", "pure-native"]);
    }
    for engine in compiled {
        for p in ["raw", "push", "pull", "push-pull"] {
            all.push((engine, Some(p)));
        }
    }
    all
}

/// `inspect` prints its value by its declared type on stderr, an `f32`
/// 1.5 as `F32(1.5)` beside an `f64`'s `F64(1.5)`, and every other
/// value in its `Debug` form as before; `log_warn`, which the binary
/// echoes, writes `1.5`. On every engine of the binary in every
/// provenance mode.
#[test]
fn inspect_prints_the_value_by_its_declared_type() {
    let mut src = String::from("input cycle: u64\n");
    let mut want = Vec::new();
    for (ty, _, text, debug) in logged_values() {
        let literal = match ty {
            "f32" => "1.5",
            "f16" => "0.25",
            "f64" => "1.5",
            "u8" => "7",
            "i64" => "-3",
            "str" => "\"hi\"",
            _ => "",
        };
        if ty == "json" {
            src.push_str("x_json := str_to_json(\"{\\\"a\\\": 1}\")\n");
        } else {
            src.push_str(&format!("extern x_{ty}: {ty} = {literal}\n"));
        }
        src.push_str(&format!(
            "i_{ty} := inspect(x_{ty}, \"{ty}\")\nw_{ty} := log_warn(x_{ty})\n"
        ));
        want.push(format!("[inspect:{ty}] {debug}"));
        want.push(format!("Warn: log_warn: {text}"));
    }
    want.sort();
    want.dedup();
    let path = write_program("inspect", &src);
    for (engine, provenance) in binary_engines() {
        let Some(got) = binary_side_lines(&path, engine, provenance) else {
            continue;
        };
        assert_eq!(got, want, "{engine} {provenance:?}\n{src}");
    }
}

/// `inspect` of an unset narrow float prints `None`, as of an unset
/// `f64`. Pure native carries no `None` and is not asked.
#[test]
fn inspect_of_an_unset_narrow_float_prints_none() {
    let src = "input cycle: u64\n\
               extern a: f32\n\
               extern w: f64\n\
               ia := inspect(a, \"a\")\n\
               iw := inspect(w, \"w\")\n";
    let path = write_program("inspect_none", src);
    for (engine, provenance) in binary_engines() {
        if engine == "pure-native" {
            continue;
        }
        let Some(got) = binary_side_lines(&path, engine, provenance) else {
            continue;
        };
        assert_eq!(
            got,
            vec!["[inspect:a] None".to_string(), "[inspect:w] None".into()],
            "{engine} {provenance:?}"
        );
    }
}

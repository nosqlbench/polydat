// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The node library reads the same way across its families and writes
//! one text form per type (library_catalog.md, "One name per
//! operation"; type_system.md §3.5), on every engine in every
//! provenance mode:
//!
//! - `sum`, `product`, `clamp` and `abs` have a form per operator
//!   family, chosen as `min` and `max` choose theirs, each in native
//!   code;
//! - every list family has one name resolved by its list's lane;
//! - `as T` from `str` is the catalog's parse for every `T` it parses,
//!   and `f as json` is a float's JSON;
//! - bytes are hex, a float is its shortest text with `.0` on a whole
//!   number, a narrow float its shortest text at its own width, a
//!   128-bit integer a JSON string, on every path;
//! - each operation has one name, the assertions are `assert_*`, and
//!   `chance` is a float indicator;
//! - a node named as a predicate (`is_…`, `has_…`, `can_…`) answers
//!   exactly one `bool`;
//! - `array_at` answers a JSON element.

use polydat::ast::Value;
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

/// The error building `src` on the interpreter gives.
fn refusal(src: &str) -> String {
    let options = CompileOptions::default().engine(Engine::Interpreter(JitMode::Off));
    match compile(src, &options) {
        Ok(_) => panic!("built, but should be refused:\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// Each `(output, value)` of `src` at cycle `cycle`, on every engine.
fn agree(src: &str, cycle: u64, want: &[(&str, Value)]) {
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[cycle]);
        for (name, value) in want {
            assert_eq!(&k.pull(name), value, "`{name}` on {engine}\n{src}");
        }
    }
}

fn json(v: serde_json::Value) -> Value {
    Value::Json(std::sync::Arc::new(v))
}

fn text(s: &str) -> Value {
    Value::Str(s.into())
}

const SCALARS: &str = "input cycle: u64\n\
    extern i: i64 = -3\n\
    extern u: u64 = 7\n\
    extern f: f64 = 2.5\n\
    extern z: f64 = -0.0\n\
    extern n: f64 = 0.0\n";

/// `sum`, `product`, `clamp` and `abs` build the form of their
/// arguments' operator family, as `min` and `max` do: the `i64` form
/// beside a signed integer, the `f64` form beside a float, the `u64`
/// form over unsigned integers and `bool`s.
#[test]
fn the_arithmetic_families_take_every_operator_family() {
    let src = format!(
        "{SCALARS}\
         si := sum(i, 2)\nsu := sum(u, 2)\nsf := sum(f, 1.5, f)\nsz := sum(z)\n\
         pi := product(i, 3)\npu := product(u, u64_gt(u, 1))\npf := product(f, 2.0)\n\
         ci := clamp(i, -2, 5)\ncl := clamp(i, -5, 5)\ncu := clamp(u, 2, 5)\ncf := clamp(f, 0, 1)\n\
         ai := abs(i)\naf := abs(z)\nw := sum(to_i64(9223372036854775807), 1)\n\
         tsi := type_of(si)\ntsf := type_of(sf)\ntci := type_of(ci)\n"
    );
    agree(
        &src,
        0,
        &[
            ("si", Value::I64(-1)),
            ("su", Value::U64(9)),
            ("sf", Value::F64(6.5)),
            ("sz", Value::F64(-0.0)),
            ("pi", Value::I64(-9)),
            ("pu", Value::U64(7)),
            ("pf", Value::F64(5.0)),
            ("ci", Value::I64(-2)),
            ("cl", Value::I64(-3)),
            ("cu", Value::U64(5)),
            ("cf", Value::F64(1.0)),
            ("ai", Value::I64(3)),
            ("af", Value::F64(0.0)),
            ("w", Value::I64(i64::MIN)),
            ("tsi", text("i64")),
            ("tsf", text("f64")),
            ("tci", text("i64")),
        ],
    );
    // A one-input float sum is the input itself, `-0.0` included.
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        assert!(k.pull("sz").as_f64().is_sign_negative(), "{engine}");
    }
}

/// The new forms run in native code on native: each is in a native
/// segment with no reason it is not native.
#[test]
fn the_arithmetic_forms_run_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    let src = format!(
        "{SCALARS}\
         si := sum(i, 2)\nsf := sum(f, 1.5)\npi := product(i, 3)\npf := product(f, 2.0)\n\
         ci := clamp(i, -2, 5)\nai := abs(i)\n"
    );
    for engine in [
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::Auto),
    ] {
        let k = build(&src, engine).expect("native builds");
        let regions = k.regions();
        for name in ["si", "sf", "pi", "pf", "ci", "ai"] {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}`"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            assert_eq!(node.not_native, None, "{engine}: `{name}`");
        }
    }
}

/// A call to an overloaded family with no arguments is refused, and an
/// integer bound of `clamp_i64` that `f64` cannot hold exactly is
/// refused when the program is built.
#[test]
fn the_arithmetic_families_refuse_what_has_no_form() {
    for name in ["sum", "product"] {
        let e = refusal(&format!("input cycle: u64\nout := {name}()\n"));
        assert!(e.contains(&format!("`{name}` takes at least")), "{e}");
    }
    let e = refusal(&format!("{SCALARS}out := clamp(i, 5, -5)\n"));
    assert!(e.contains("min (5) must be <= max (-5)"), "{e}");
    let e = refusal(&format!("{SCALARS}out := clamp(i, 0.5, 5)\n"));
    assert!(e.contains("must be a whole number"), "{e}");
    let e = refusal(&format!("{SCALARS}out := abs(u)\n"));
    assert!(e.contains("cannot connect u64"), "{e}");
}

const LISTS: &str = "input cycle: u64\n\
    extern vi: vec_i32 = \"[3,1,2]\"\n\
    extern vl: vec_i64 = \"[3,1,2]\"\n\
    extern vf: vec_f64 = \"[1.5,-2.0]\"\n\
    extern vh: vec_f32 = \"[1.5,-2.0]\"\n\
    extern vs: vec_str = \"[\\\"p\\\",\\\"q\\\"]\"\n";

/// Every list family has one name, resolved by the lane of its list,
/// and it answers what the lane's suffixed form answers, which stays
/// callable.
#[test]
fn every_list_family_has_one_name_resolved_by_its_lane() {
    let calls: [(&str, &str, &str); 10] = [
        ("len", "vec_len", ""),
        ("at", "vec_at", ", 1"),
        ("min", "vec_min", ""),
        ("max", "vec_max", ""),
        ("contains", "vec_contains", ", X"),
        ("position", "vec_position", ", X"),
        ("below", "vec_count_below", ", X"),
        ("inter", "vec_intersect_count", ", L"),
        ("seteq", "vec_set_eq", ", L"),
        ("eq", "vec_eq", ", L"),
    ];
    let lanes: [(&str, &str, &str); 5] = [
        ("vi", "i32", "to_i64(1)"),
        ("vl", "i64", "to_i64(1)"),
        ("vf", "f64", "1.5"),
        ("vh", "f32", "1.5"),
        ("vs", "str", "\"q\""),
    ];
    let mut src = String::from(LISTS);
    let mut pairs = Vec::new();
    for (list, lane, x) in lanes {
        for (short, name, rest) in calls {
            let rest = rest.replace('X', x).replace('L', list);
            let over = format!("o_{short}_{list}");
            let typed = format!("t_{short}_{list}");
            src.push_str(&format!("{over} := {name}({list}{rest})\n"));
            src.push_str(&format!("{typed} := {name}_{lane}({list}{rest})\n"));
            pairs.push((over, typed));
        }
    }
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        for (over, typed) in &pairs {
            assert_eq!(k.pull(over), k.pull(typed), "`{over}` on {engine}");
        }
        assert_eq!(k.pull("o_len_vs"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("o_at_vi"), Value::I64(1), "{engine}");
        assert_eq!(k.pull("o_contains_vs"), Value::Bool(true), "{engine}");
    }
}

/// `as T` from `str` reads the text as the catalog's parse does, for
/// every `T` it parses, and `f as json` is the float's JSON.
#[test]
fn as_from_str_is_the_catalogs_parse() {
    let src = "input cycle: u64\nextern f: f64 = 2.5\n\
        a := \"5\" as u8\nb := \"-5\" as i64\nc := \"2.5\" as f64\n\
        d := \"[1, {\\\"k\\\": 2}]\" as json\ne := \"ff00\" as bytes\nh := \"true\" as bool\n\
        v := \"[1,2]\" as vec_i32\nfj := f as json\nta := type_of(a)\n";
    agree(
        src,
        0,
        &[
            ("a", Value::U64(5)),
            ("b", Value::I64(-5)),
            ("c", Value::F64(2.5)),
            ("d", json(serde_json::json!([1, {"k": 2}]))),
            ("e", Value::Bytes(std::sync::Arc::from(&[0xffu8, 0][..]))),
            ("h", Value::Bool(true)),
            ("fj", json(serde_json::json!(2.5))),
            ("ta", text("u8")),
        ],
    );
    // A narrowing of a float is still the author's choice of rounding.
    let e = refusal("input cycle: u64\nextern f: f64 = 2.5\nn := f as u64\n");
    assert!(e.contains("trunc_u64") && e.contains("floor_u64"), "{e}");
}

/// Bytes are written as lowercase hex on every path: `as str`, `+`,
/// `str_concat`, interpolation, `printf` and their JSON.
#[test]
fn bytes_are_hex_on_every_path() {
    let src = "input cycle: u64\nextern s: str = \"ab\"\nextern by: bytes = \"7879\"\n\
        a := by as str\nb := s + by\nc := str_concat(s, by)\nd := \"{by}\"\n\
        e := printf(\"{}\", by)\nj := json_array(by)\nt := to_json(by)\n";
    agree(
        src,
        0,
        &[
            ("a", text("7879")),
            ("b", text("ab7879")),
            ("c", text("ab7879")),
            ("d", text("7879")),
            ("e", text("7879")),
            ("j", json(serde_json::json!(["7879"]))),
            ("t", json(serde_json::json!("7879"))),
        ],
    );
}

/// A float is written as the shortest text that reads back as it, with
/// `.0` on a whole number, on every path; a narrow float as the shortest
/// text that reads back as it at its own width (`0.1` for the `f32`
/// nearest 0.1), on every path, as its JSON is.
#[test]
fn a_float_has_one_text_on_every_path() {
    let src = "input cycle: u64\nextern s: str = \"ab\"\nextern w: f64 = 1.0\n\
        extern g: f32 = 0.1\nextern h: f32 = 1.5\n\
        a := w as str\nb := s + w\nc := str_concat(s, w)\nd := \"{w}\"\ne := printf(\"{}\", w)\n\
        ga := g as str\ngb := s + g\ngd := \"{g}\"\nge := printf(\"{}\", g)\ngj := json_array(g)\n\
        ha := h as str\nhb := s + h\n";
    let g = "0.1";
    agree(
        src,
        0,
        &[
            ("a", text("1.0")),
            ("b", text("ab1.0")),
            ("c", text("ab1.0")),
            ("d", text("1.0")),
            ("e", text("1.0")),
            ("ga", text(g)),
            ("gb", text(&format!("ab{g}"))),
            ("gd", text(g)),
            ("ge", text(g)),
            ("gj", json(serde_json::json!([0.1]))),
            ("ha", text("1.5")),
            ("hb", text("ab1.5")),
        ],
    );
}

/// A float list's text writes each element as its scalar is written:
/// an `f32` element as the shortest text that reads back as it at its
/// own width, and an `f16` element likewise.
#[test]
fn a_narrow_float_list_writes_its_elements_as_their_scalars() {
    let v = Value::VecF32(polydat::ast::SliceArc::from_vec(vec![0.1f32, 1.0]));
    assert_eq!(v.to_display_string(), "[0.1,1.0]");
    assert_eq!(v.to_json_value().to_string(), "[0.1,1.0]");
    let h = Value::VecF16(polydat::ast::SliceArc::from_vec(vec![
        polydat::half::f16::from_f32(0.1),
        polydat::half::f16::from_f32(-2.5),
    ]));
    assert_eq!(h.to_display_string(), "[0.1,-2.5]");
    assert_eq!(h.to_json_value().to_string(), "[0.1,-2.5]");
}

/// A 128-bit integer is the JSON string of its digits wherever it is
/// written as JSON: its JSON projection, the JSON nodes, and a tile
/// hole at a JSON value position.
#[test]
fn a_128_bit_integer_is_a_json_string_everywhere() {
    // A computed `u128`, which every engine carries; an extern of one
    // is the interpreter's only.
    let big = u64::MAX.to_string();
    let src = "input cycle: u64\nw := __u64_to_u128(cycle)\n\
         a := to_json(w)\nb := json_array(w)\n\
         tile t : json := { \"w\": ${w} }\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[u64::MAX]);
        assert_eq!(k.pull("a"), json(serde_json::json!(big)), "{engine}");
        assert_eq!(k.pull("b"), json(serde_json::json!([big])), "{engine}");
        let tile: serde_json::Value =
            serde_json::from_str(k.pull("t").as_str()).expect("the tile is JSON");
        assert_eq!(tile, serde_json::json!({ "w": big }), "{engine}");
    }
}

/// Each operation has one name: the duplicates are gone, and the names
/// kept answer as their twins did.
#[test]
fn each_operation_has_one_name() {
    for gone in [
        "f64_to_u64(f)",
        "round_to_u64(f)",
        "floor_to_u64(f)",
        "ceil_to_u64(f)",
        "xxh3(cycle)",
        "is_positive(cycle)",
        "in_range(cycle, 0, 9)",
        "is_one_of(cycle, 0, 1)",
        "required(cycle)",
        "matches(\"a\", \"a\")",
    ] {
        let e = refusal(&format!(
            "input cycle: u64\nextern f: f64 = 2.5\nout := {gone}\n"
        ));
        assert!(e.contains("unknown function"), "{gone}: {e}");
    }
    let src = "input cycle: u64\nextern f: f64 = 2.5\n\
        t := trunc_u64(f)\nr := round_u64(f)\nl := floor_u64(f)\nc := ceil_u64(f)\n\
        h := xxhash3(cycle)\np := assert_positive(u64_add(cycle, 1))\n\
        g := assert_in_range(cycle, 0, 9)\no := assert_one_of(cycle, 3, 4)\n\
        d := assert_defined(cycle)\nm := assert_matches(\"ab\", \"^a\")\n";
    agree(
        src,
        3,
        &[
            ("t", Value::U64(2)),
            ("r", Value::U64(3)),
            ("l", Value::U64(2)),
            ("c", Value::U64(3)),
            ("p", Value::U64(4)),
            ("g", Value::U64(3)),
            ("o", Value::U64(3)),
            ("d", Value::U64(3)),
            ("m", text("ab")),
        ],
    );
}

/// An assertion stops the run with its own name in the message, on
/// every engine.
#[test]
fn an_assertion_names_itself_when_it_fails() {
    let src = "input cycle: u64\nout := assert_in_range(cycle, 5, 9)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[1]);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("out")));
        let payload = caught.expect_err("an assertion that fails stops the run");
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(
            msg.contains("assert_in_range: value 1 outside [5, 9]"),
            "{engine}: {msg}"
        );
    }
}

/// `chance` is the float indicator of the event `unfair_coin` answers
/// as a `bool`, and `random_bool` and `coin_flip` take the same `p`,
/// refused out of `[0, 1]` alike.
#[test]
fn chance_is_a_float_and_the_coins_take_one_p() {
    let src = "input cycle: u64\nx := hash(cycle)\nc := chance(x, 0.5)\nb := unfair_coin(x, 0.5)\n\
        tc := type_of(c)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..20 {
            k.put_coordinates(&[cycle]);
            let want = if k.pull("b").as_bool() { 1.0 } else { 0.0 };
            assert_eq!(k.pull("c"), Value::F64(want), "{engine} at {cycle}");
            assert_eq!(k.pull("tc"), text("f64"), "{engine}");
        }
    }
    agree(
        "input cycle: u64\na := coin_flip(cycle, 1.0)\nb := coin_flip(cycle, 0.0)\n",
        5,
        &[("a", Value::Bool(true)), ("b", Value::Bool(false))],
    );
    for call in ["random_bool(2.0)", "coin_flip(cycle, 2.0)"] {
        let e = refusal(&format!("input cycle: u64\nout := {call}\n"));
        assert!(e.contains("p must be in [0, 1], got 2"), "{call}: {e}");
    }
}

/// `array_at` answers its element as JSON, the element `for k in {j}`
/// yields, nested structure included; `array_len` counts a JSON array.
#[test]
fn array_at_answers_a_json_element() {
    let src = "input cycle: u64\nextern j: json = \"[1, [2, 3], \\\"s\\\"]\"\n\
        a := array_at(j, 0)\nb := array_at(j, 1)\nc := array_at(j, 5)\nn := array_len(j)\n\
        t := array_at(\"[4]\" as json, 0)\nta := type_of(a)\n";
    agree(
        src,
        0,
        &[
            ("a", json(serde_json::json!(1))),
            ("b", json(serde_json::json!([2, 3]))),
            ("c", json(serde_json::json!("s"))),
            ("n", Value::U64(3)),
            ("t", json(serde_json::json!(4))),
            ("ta", text("json")),
        ],
    );
}

/// Every registered node named as a predicate (`is_…`, `has_…`, `can_…`)
/// answers exactly one `bool`, so its call is assigned wherever a `bool`
/// is (library_catalog.md, "Predicate names"); and the rule's refusal
/// names the node, the prefix and what it answers.
#[test]
fn a_predicate_name_answers_one_bool() {
    use polydat::ast::PortType;
    use polydat::dsl::registry::{predicate_refusal, registry};
    let predicates: Vec<_> = registry()
        .into_iter()
        .filter(|sig| {
            ["is_", "has_", "can_"]
                .iter()
                .any(|p| sig.name.starts_with(p))
        })
        .collect();
    assert!(
        predicates.iter().any(|sig| sig.name == "is_stable"),
        "is_stable is a predicate"
    );
    for sig in &predicates {
        assert_eq!(
            (sig.outputs, sig.output_port),
            (1, Some(PortType::Bool)),
            "`{}` is named as a predicate and must answer exactly one bool",
            sig.name
        );
    }
    assert_eq!(predicate_refusal("is_stable", &[PortType::Bool]), None);
    assert_eq!(
        predicate_refusal("stability", &[PortType::F64, PortType::Bool]),
        None
    );
    assert_eq!(
        predicate_refusal("is_ready", &[PortType::F64, PortType::Bool]).as_deref(),
        Some(
            "`is_ready` is named as a predicate (`is_…`), so it answers exactly one bool, \
             and its registration answers (f64, bool); a node whose answer is structured \
             or not a bool takes a name without `is_`"
        )
    );
    assert!(predicate_refusal("has_rows", &[PortType::U64]).is_some());
    assert!(predicate_refusal("can_retry", &[]).is_some());
}

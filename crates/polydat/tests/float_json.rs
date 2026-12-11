// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A float JSON has no number for is `null` in every JSON output
//! (type_system.md §3.4; polytile.md §4.3).
//!
//! JSON has no NaN or infinity. Every producer of JSON from a float
//! writes NaN, `inf` and `-inf` as `null`, and any other float, `-0.0`
//! among them, as its number: the JSON nodes (`to_json`, `json_with`,
//! `json_array`), the boundary conversions of a float and of a float
//! list to `json`, and of a float list to `str` (its JSON array), the JSONL rows
//! of `emit_row` and of `polydat run --emit jsonl`, and a tile hole at a
//! JSON value position, bare, raw, formatted and as a list. Each output
//! here parses as JSON, on every engine, for each of the five values,
//! alone and in lists of every float carrier. A text position (a `text`
//! tile, a JSON string) writes the value's own text, `NaN`, `inf` and
//! `-inf`, which is a fine spelling there.

use polydat::ast::{SliceArc, Value};
use polydat::dsl::{CompileOptions, compile};
use polydat::{Engine, JitMode, Provenance};

/// Every engine in every provenance mode it has, pure native among
/// them: no output here is `None`.
fn every_engine() -> Vec<Engine> {
    let modes = [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ];
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(modes.iter().map(|&p| Engine::Closures(p)));
    if cfg!(feature = "jit") {
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// The five values: the three JSON has no number for, `-0.0`, and a
/// finite one.
const VALUES: [f64; 5] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 1.5];

/// `f` as JSON: `null` for a float JSON has no number for, else the
/// number.
fn want(f: f64) -> serde_json::Value {
    serde_json::Number::from_f64(f).map_or(serde_json::Value::Null, serde_json::Value::Number)
}

/// A JSON array of [`want`] of each element.
fn want_list(fs: &[f64]) -> serde_json::Value {
    serde_json::Value::Array(fs.iter().map(|&f| want(f)).collect())
}

/// `text` parsed as JSON, or a failure naming what produced it.
fn parse(text: &str, what: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{what} is not JSON: {e}: {text:?}"))
}

/// A JSON output's value: a `Value::Json` as it is, and text parsed.
fn json_of(v: &Value, what: &str) -> serde_json::Value {
    match v {
        Value::Json(j) => {
            // The value's serialization is JSON too.
            parse(&j.to_string(), what)
        }
        Value::Str(s) => parse(s, what),
        other => panic!("{what}: expected JSON or its text, got {other:?}"),
    }
}

/// Two JSON values the same, a float by its bits, so `-0.0` is told
/// from `0.0`.
fn same(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value as J;
    match (a, b) {
        (J::Number(x), J::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
            _ => x == y,
        },
        (J::Array(x), J::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (J::Object(x), J::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

fn assert_same(got: &serde_json::Value, want: &serde_json::Value, what: &str) {
    assert!(same(got, want), "{what}: got {got}, want {want}");
}

const PROGRAM: &str = "\
extern x: f64
extern n: f32
extern v: vec_f64
extern w: vec_f32
extern h: vec_f16
a := to_json(x)
b := json_with(\"k\", x)
c := json_array(x, v)
d := __f64_to_json(x)
e := __f32_to_json(n)
fv := __vec_f64_to_json(v)
fw := __vec_f32_to_json(w)
fh := __vec_f16_to_json(h)
sv := __vec_f64_to_str(v)
sw := __vec_f32_to_str(w)
sh := __vec_f16_to_str(h)
tile t : json := {\"x\": ${x}, \"raw\": ${x!}, \"fmt\": ${x | .2}, \"n\": ${n}, \"v\": ${v}, \"w\": ${w}, \"h\": ${h}, \"in\": \"${x}\"}
tile tt : text := \"${x} ${v}\"
";

/// Each list holds the five values, so a list of each carrier holds a
/// value JSON has no number for beside ones it has.
fn lists() -> (Vec<f64>, Vec<f32>, Vec<polydat::half::f16>) {
    let v = VALUES.to_vec();
    let w = VALUES.iter().map(|&f| f as f32).collect();
    let h = VALUES
        .iter()
        .map(|&f| polydat::half::f16::from_f64(f))
        .collect();
    (v, w, h)
}

/// Every JSON producer over a scalar and over lists of every float
/// carrier, on every engine: each output parses as JSON, a float JSON
/// has no number for is `null`, and any other float is its number.
#[test]
fn every_json_producer_writes_a_non_finite_float_as_null_on_every_engine() {
    let (v, w, h) = lists();
    let list = want_list(&VALUES);
    for engine in every_engine() {
        let mut k = compile(PROGRAM, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("v", Value::VecF64(SliceArc::from_vec(v.clone())))
            .unwrap();
        k.set_input("w", Value::VecF32(SliceArc::from_vec(w.clone())))
            .unwrap();
        k.set_input("h", Value::VecF16(SliceArc::from_vec(h.clone())))
            .unwrap();
        for (cycle, &x) in VALUES.iter().enumerate() {
            k.set_input("x", Value::F64(x)).unwrap();
            // An `f32` is carried as its bit pattern (type_system.md §2.3).
            k.set_input("n", Value::U64(u64::from((x as f32).to_bits())))
                .unwrap();
            k.put_coordinates(&[cycle as u64][..k.coord_slots().min(1)]);
            let at = |name: &str| format!("{engine} x={x:?}: {name}");
            let pull =
                |k: &mut Box<dyn polydat::Kernel>, name: &str| json_of(&k.pull(name), &at(name));
            assert_same(&pull(&mut k, "a"), &want(x), &at("to_json"));
            assert_same(
                &pull(&mut k, "b"),
                &serde_json::json!({ "k": want(x) }),
                &at("json_with"),
            );
            assert_same(
                &pull(&mut k, "c"),
                &serde_json::json!([want(x), list.clone()]),
                &at("json_array"),
            );
            assert_same(&pull(&mut k, "d"), &want(x), &at("__f64_to_json"));
            assert_same(
                &pull(&mut k, "e"),
                &want(f64::from(x as f32)),
                &at("__f32_to_json"),
            );
            for name in ["fv", "sv"] {
                assert_same(&pull(&mut k, name), &list, &at(name));
            }
            let narrow: Vec<f64> = w.iter().map(|&f| f64::from(f)).collect();
            for name in ["fw", "sw"] {
                assert_same(&pull(&mut k, name), &want_list(&narrow), &at(name));
            }
            let half: Vec<f64> = h.iter().map(|f| f.to_f64()).collect();
            for name in ["fh", "sh"] {
                assert_same(&pull(&mut k, name), &want_list(&half), &at(name));
            }

            // The tile is a JSON document: each value position holds
            // `null` or the number, raw or not and under a format, and
            // a list holds `null` where its element has no number. A
            // hole inside a JSON string writes the text.
            let tile = k.pull("t");
            let doc = json_of(&tile, &at("tile"));
            assert_same(&doc["x"], &want(x), &at("tile x"));
            assert_same(&doc["raw"], &want(x), &at("tile raw"));
            let fmt = if x.is_finite() {
                parse(&format!("{x:.2}"), "the format")
            } else {
                serde_json::Value::Null
            };
            assert_same(&doc["fmt"], &fmt, &at("tile .2"));
            assert_same(&doc["n"], &want(f64::from(x as f32)), &at("tile f32"));
            assert_same(&doc["v"], &list, &at("tile vec_f64"));
            assert_same(&doc["w"], &want_list(&narrow), &at("tile vec_f32"));
            assert_same(&doc["h"], &want_list(&half), &at("tile vec_f16"));
            assert_eq!(
                doc["in"],
                serde_json::json!(format!("{x:?}")),
                "{}",
                at("tile in string")
            );
            if x == 0.0 {
                assert!(
                    tile.as_str().contains("\"x\": -0.0"),
                    "{}: -0.0 keeps its sign: {tile:?}",
                    at("tile")
                );
            }

            // A text tile writes the value's own text.
            let text = k.pull("tt");
            assert!(
                text.as_str().starts_with(&format!("{x:?} [")),
                "{}: {text:?}",
                at("text tile")
            );
        }
    }
}

/// `emit_row`'s JSONL row is a JSON object whose float members are
/// `null` where JSON has no number, on every engine; its `csv`, `map`
/// and `text` rows write the value's text.
#[test]
fn an_emitted_jsonl_row_writes_a_non_finite_float_as_null_on_every_engine() {
    let src = "extern x: f64\nextern v: vec_f64\n\
               r := emit_row(\"jsonl\", \"x,v\", x, v)\n\
               c := emit_row(\"csv\", \"x\", x)\n";
    for engine in every_engine() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("v", Value::VecF64(SliceArc::from_vec(VALUES.to_vec())))
            .unwrap();
        for (cycle, &x) in VALUES.iter().enumerate() {
            let _ = polydat::library::emit::take_rows();
            k.set_input("x", Value::F64(x)).unwrap();
            k.put_coordinates(&[cycle as u64][..k.coord_slots().min(1)]);
            let _ = k.pull("r");
            let _ = k.pull("c");
            let rows = polydat::library::emit::take_rows();
            let json = rows
                .iter()
                .find(|r| r.starts_with('{'))
                .unwrap_or_else(|| panic!("{engine} x={x:?}: no JSONL row in {rows:?}"));
            let doc = parse(json, &format!("{engine} x={x:?}: the JSONL row"));
            assert_same(&doc["x"], &want(x), &format!("{engine} x={x:?}: row x"));
            assert_same(
                &doc["v"],
                &want_list(&VALUES),
                &format!("{engine} x={x:?}: row v"),
            );
            assert!(
                rows.iter().any(|r| r == &format!("{x:?}")),
                "{engine} x={x:?}: the csv row writes the text: {rows:?}"
            );
        }
    }
}

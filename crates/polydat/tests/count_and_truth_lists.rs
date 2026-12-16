// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The `vec_u64` and `vec_bool` lists (type_system.md §1.7) on every
//! engine and provenance mode: their list families, their reductions
//! (an exact `u64` sum, `None` past `u64::MAX`, and a count of trues),
//! their literals, typed by a declared port or by their elements, their
//! conversions, a host's writes of one, and the refusals each has.

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

fn u64s(v: &[u64]) -> Value {
    Value::VecU64(SliceArc::from_vec(v.to_vec()))
}

fn bools(v: &[bool]) -> Value {
    Value::VecBool(SliceArc::from_vec(v.to_vec()))
}

/// Every engine in every provenance mode it builds, pure native when
/// `pure` and the build has the jit.
fn engines(pure: bool) -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Interpreter(JitMode::Force));
    }
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(mode));
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            if pure {
                all.push(Engine::PureNative(mode));
            }
        }
    }
    all
}

/// `src` on `engine`, or `None` for a provenance mode the engine does
/// not have.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    match compile(src, &CompileOptions::default().engine(engine)) {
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

/// Each of `outputs` of `src` at `cycle`, after the host writes each of
/// `inputs`, on every engine (pure native when `pure`), which all agree.
fn on_every_engine(
    src: &str,
    inputs: &[(&str, Value)],
    cycle: u64,
    outputs: &[&str],
    pure: bool,
) -> Vec<Value> {
    let mut first: Option<(Engine, Vec<Value>)> = None;
    for engine in engines(pure) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for (name, value) in inputs {
            k.set_input(name, value.clone())
                .unwrap_or_else(|e| panic!("{engine}: {name}: {e}"));
        }
        k.put_coordinates(&[cycle]);
        let got: Vec<Value> = outputs.iter().map(|o| k.pull(o)).collect();
        match &first {
            None => first = Some((engine, got)),
            Some((e0, want)) => assert_eq!(&got, want, "{engine} against {e0}\n{src}"),
        }
    }
    first.expect("an engine").1
}

/// The refusal `src` is built with, the same on every engine.
fn refused(src: &str) -> String {
    let mut text: Option<String> = None;
    for engine in engines(true) {
        let e = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => e.to_string(),
        };
        match &text {
            None => text = Some(e),
            Some(t) => assert_eq!(&e, t, "{engine}"),
        }
    }
    text.expect("an engine")
}

/// Every family over a `vec_u64`, the host writing the lists: a length,
/// an element and `None` past the end, the least and the greatest, a
/// membership, a position, a rank, an intersection, and both equalities.
#[test]
fn a_u64_list_has_every_family() {
    let src = "input cycle: u64\nextern a: vec_u64\nextern b: vec_u64\nextern x: u64\n\
               len := vec_len(a)\nat := vec_at(a, cycle)\nlo := vec_min(a)\nhi := vec_max(a)\n\
               has := vec_contains(a, x)\npos := vec_position(a, x)\nbelow := vec_count_below(a, x)\n\
               both := vec_intersect_count(a, b)\nsame_set := vec_set_eq(a, b)\nsame := vec_eq(a, b)\n";
    let outs = [
        "len", "at", "lo", "hi", "has", "pos", "below", "both", "same_set", "same",
    ];
    let big = u64::MAX;
    let inputs = [
        ("a", u64s(&[7, big, 3, 7])),
        ("b", u64s(&[3, big, 7])),
        ("x", Value::U64(big)),
    ];
    // `None` past the end: the engines that keep one.
    let past = on_every_engine(src, &inputs, 9, &["at"], false);
    assert_eq!(past, vec![Value::None]);
    let got = on_every_engine(src, &inputs, 1, &outs, true);
    assert_eq!(
        got,
        vec![
            Value::U64(4),
            Value::U64(big),
            Value::U64(3),
            Value::U64(big),
            Value::Bool(true),
            Value::U64(1),
            Value::U64(3),
            Value::U64(3),
            Value::Bool(true),
            Value::Bool(false),
        ]
    );
}

/// The families over a `vec_bool`: no order, so no least, greatest or
/// rank; a count of trues where a numeric list has a sum.
#[test]
fn a_bool_list_has_the_families_that_do_not_order() {
    let src = "input cycle: u64\nextern a: vec_bool\nextern b: vec_bool\nextern x: bool\n\
               len := vec_len(a)\nat := vec_at(a, cycle)\nhas := vec_contains(a, x)\n\
               pos := vec_position(a, x)\nboth := vec_intersect_count(a, b)\n\
               same_set := vec_set_eq(a, b)\nsame := vec_eq(a, b)\ntrues := vec_count_true(a)\n";
    let outs = [
        "len", "at", "has", "pos", "both", "same_set", "same", "trues",
    ];
    let inputs = [
        ("a", bools(&[true, false, true])),
        ("b", bools(&[false, true])),
        ("x", Value::Bool(false)),
    ];
    let got = on_every_engine(src, &inputs, 2, &outs, true);
    assert_eq!(
        got,
        vec![
            Value::U64(3),
            Value::Bool(true),
            Value::Bool(true),
            Value::U64(1),
            Value::U64(2),
            Value::Bool(true),
            Value::Bool(false),
            Value::U64(2),
        ]
    );
    assert_eq!(
        on_every_engine(src, &inputs, 3, &["at"], false),
        vec![Value::None]
    );
    // The families that order or add reach a `bool` list by its
    // widening to `vec_u64`, each `true` a `1`.
    let src = "input cycle: u64\nextern a: vec_bool\nlo := vec_min(a)\nhi := vec_max(a)\n\
               s := vec_sum(a)\nbelow := vec_count_below(a, 1)\n";
    let got = on_every_engine(
        src,
        &[("a", bools(&[true, false, true]))],
        0,
        &["lo", "hi", "s", "below"],
        true,
    );
    assert_eq!(
        got,
        vec![Value::U64(0), Value::U64(1), Value::U64(2), Value::U64(1)]
    );
}

/// The reductions of a `vec_u64`: the sum exact, `None` when it passes
/// `u64::MAX`, `0` for an empty list; the mean and the variance as
/// `f64`s by Welford's algorithm.
#[test]
fn a_u64_list_sums_exactly_or_answers_none() {
    let src = "input cycle: u64\nextern a: vec_u64\ns := vec_sum(a)\nm := vec_mean(a)\nv := vec_variance(a)\n";
    let got = on_every_engine(src, &[("a", u64s(&[2, 4, 6]))], 0, &["s", "m", "v"], true);
    assert_eq!(got, vec![Value::U64(12), Value::F64(4.0), Value::F64(4.0)]);
    let max = u64::MAX;
    let got = on_every_engine(src, &[("a", u64s(&[max - 1, 1]))], 0, &["s"], true);
    assert_eq!(got, vec![Value::U64(max)]);
    let got = on_every_engine(src, &[("a", u64s(&[max, 1]))], 0, &["s"], false);
    assert_eq!(got, vec![Value::None]);
    let got = on_every_engine(src, &[("a", u64s(&[]))], 0, &["s", "m"], false);
    assert_eq!(got, vec![Value::U64(0), Value::None]);
}

/// A list literal takes the list type of the port or the slot that
/// declares one, and otherwise its elements': `vec_u64` for integers
/// none of which is negated, `vec_i64` with one negated, `vec_bool` for
/// bools. A literal out of its declared element type is refused, naming
/// the element.
#[test]
fn list_literals_are_typed_by_their_port_or_their_elements() {
    let src = "input cycle: u64\nextern d: vec_u64 = [5, 18446744073709551615]\n\
               u := [3, 1, 2]\ni := [3, -1]\nb := [true, false, true]\n\
               n := vec_len_u64([4, 5])\nc := vec_count_true([false, true])\n\
               t := type_of(u)\nti := type_of(i)\ntb := type_of(b)\n";
    let got = on_every_engine(
        src,
        &[],
        0,
        &["d", "u", "i", "b", "n", "c", "t", "ti", "tb"],
        true,
    );
    assert_eq!(
        got,
        vec![
            u64s(&[5, u64::MAX]),
            u64s(&[3, 1, 2]),
            Value::VecI64(SliceArc::from_vec(vec![3, -1])),
            bools(&[true, false, true]),
            Value::U64(2),
            Value::U64(1),
            Value::Str("vec_u64".into()),
            Value::Str("vec_i64".into()),
            Value::Str("vec_bool".into()),
        ]
    );
    assert_eq!(
        refused("extern d: vec_u64 = [1, -2]\nr := d\n"),
        "extern 'd' default: element -2 of the list: value -2 out of u64 range \
         [0, 18446744073709551615]"
    );
    assert!(
        refused("r := [1, true]\n")
            .ends_with("a list literal holds numbers, strings or bools, one kind"),
    );
}

/// The conversions follow the scalars': a `bool` list widens to every
/// numeric list as 1 and 0, a `u64` list to `vec_f64`; text and JSON
/// both ways; a `vec_u64` and a `vec_i64` are not one another's
/// widening, so each is refused where the other is declared.
#[test]
fn the_lists_convert_as_their_scalars_do() {
    let src = "input cycle: u64\nextern b: vec_bool\nextern u: vec_u64\n\
               as_f := u as vec_f64\nb_text := b as str\nu_text := u as str\nu_json := u as json\n\
               widened := vec_sum_i64(b)\nback := str_to_vec_bool(b_text)\nback_u := str_to_vec_u64(u_text)\n";
    let got = on_every_engine(
        src,
        &[
            ("b", bools(&[true, false, true])),
            ("u", u64s(&[1, u64::MAX])),
        ],
        0,
        &[
            "as_f", "b_text", "u_text", "u_json", "widened", "back", "back_u",
        ],
        true,
    );
    assert_eq!(
        got,
        vec![
            Value::VecF64(SliceArc::from_vec(vec![1.0, u64::MAX as f64])),
            Value::Str("[true,false,true]".into()),
            Value::Str("[1,18446744073709551615]".into()),
            Value::Json(std::sync::Arc::new(serde_json::json!([1u64, u64::MAX]))),
            Value::I64(2),
            bools(&[true, false, true]),
            u64s(&[1, u64::MAX]),
        ]
    );
    let e = refused("input cycle: u64\nextern i: vec_i64\nr := vec_sum_u64(i)\n");
    assert!(
        e.contains("cannot connect vec_i64 output to vec_u64 input"),
        "{e}"
    );
    let e = refused("input cycle: u64\nextern u: vec_u64\nr := vec_sum_i64(u)\n");
    assert!(
        e.contains("cannot connect vec_u64 output to vec_i64 input"),
        "{e}"
    );
}

/// A list a binding or an extern holds, passed where its type does not
/// go, is refused naming the binding or the extern as the program
/// writes it, never the passthrough it is read through (`__port_ls_u`):
/// the statement superfuzzer's mutant `vec_le>(ls_u)`, a comparison of
/// a coordinate with a sum of a list.
#[test]
fn a_list_of_the_wrong_type_is_refused_by_its_written_name() {
    let tail = "+ vec_max(ls_u) + vec_min(ls_u)\n";
    let want = "type mismatch: cannot connect vec_u64 output to f64 input\n\n  'ls_u'  \
                ──(vec_u64)──▶  input 0 of `(ls_u + vec_max(ls_u))` at line 3, col 17, which \
                expects f64\n\n";
    for declared in ["ls_u := [3, 1, 3]", "extern ls_u: vec_u64 = [3, 1]"] {
        let src = format!("input cycle: u64\n{declared}\nls_a := vec_le>(ls_u) {tail}");
        assert_eq!(refused(&src), want, "{src}");
    }
}

/// A host writes a `vec_u64` and a `vec_bool` by value, and is refused
/// a list of another lane, which is no widening of either.
#[test]
fn a_host_writes_the_lists_by_value() {
    let src = "input cycle: u64\nextern u: vec_u64\nextern b: vec_bool\n\
               n := vec_len(u)\nt := vec_count_true(b)\n";
    let got = on_every_engine(
        src,
        &[("u", u64s(&[1, 2, 3])), ("b", bools(&[true, true]))],
        0,
        &["n", "t"],
        true,
    );
    assert_eq!(got, vec![Value::U64(3), Value::U64(2)]);
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        let e = k
            .set_input("u", Value::VecI64(SliceArc::from_vec(vec![1, 2])))
            .expect_err("a vec_i64 written to a vec_u64 slot");
        assert_eq!(
            e.to_string(),
            "type mismatch writing to slot 'u': expected VecU64, got VecI64 (no auto-adapter \
             available)",
            "{engine}"
        );
    }
}

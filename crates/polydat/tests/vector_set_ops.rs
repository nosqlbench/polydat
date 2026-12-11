// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Element and set operations over every vector carrier, on every
//! engine and provenance mode, the parses that get a list onto a wire,
//! and the two string readings that go with them.
//!
//! These exist so a host can ask "what is this record's rank among the
//! matching ones" and "how many match" as functions of a list, rather
//! than as a counter advancing over a visit order that polydat does not
//! promise (docs/design/runtime_model.md §9.1).

use polydat::dsl::{CompileOptions, compile};

/// Compile on the default engine, set the coordinate, read the outputs.
fn run(src: &str, names: &[&str]) -> Vec<String> {
    let mut k = compile(src, &CompileOptions::default()).unwrap_or_else(|e| panic!("{e}\n{src}"));
    k.put_coordinates(&[0]);
    names
        .iter()
        .map(|n| k.pull(n).to_display_string())
        .collect()
}

/// [`run`], reading each output as its `Value`, so a `None` is told
/// from an empty string.
fn run_values(src: &str, names: &[&str]) -> Vec<polydat::ast::Value> {
    let mut k = compile(src, &CompileOptions::default()).unwrap_or_else(|e| panic!("{e}\n{src}"));
    k.put_coordinates(&[0]);
    names.iter().map(|n| k.pull(n)).collect()
}

const ORDS: &str = concat!(
    "input cycle: u64\n",
    "list := \"[3, 9, 14, 20]\"\n",
    "ords := str_to_vec_i32(list)\n",
);

#[test]
fn a_list_answers_its_length_elements_and_bounds() {
    let src = format!(
        "{ORDS}{}",
        concat!(
            "n := vec_len_i32(ords)\n",
            "first := vec_at_i32(ords, 0)\n",
            "third := vec_at_i32(ords, 2)\n",
            "past := vec_at_i32(ords, 99)\n",
            "hi := vec_max_i32(ords)\n",
            "lo := vec_min_i32(ords)\n",
        )
    );
    use polydat::ast::Value;
    assert_eq!(
        run_values(&src, &["n", "first", "third", "past", "hi", "lo"]),
        // Past the end answers rather than failing: there is no element
        // there, which is `None`, not a `0` that could be one.
        vec![
            Value::U64(4),
            Value::I64(3),
            Value::I64(14),
            Value::None,
            Value::I64(20),
            Value::I64(3)
        ]
    );
}

/// The largest and smallest of an empty list do not exist: `None`,
/// where a count of it is a real 0.
#[test]
fn an_empty_list_has_no_extremes() {
    let src = concat!(
        "input cycle: u64\n",
        "e := str_to_vec_i32(\"[]\")\n",
        "n := vec_len_i32(e)\n",
        "hi := vec_max_i32(e)\n",
        "lo := vec_min_i32(e)\n",
        "e64 := str_to_vec_i64(\"[]\")\n",
        "hi64 := vec_max_i64(e64)\n",
        "lo64 := vec_min_i64(e64)\n",
        "below := vec_count_below_i32(e, to_i64(3))\n",
        "pos := vec_position_i32(e, to_i64(3))\n",
    );
    use polydat::ast::Value;
    assert_eq!(
        run_values(src, &["n", "hi", "lo", "hi64", "lo64", "below", "pos"]),
        vec![
            Value::U64(0),
            Value::None,
            Value::None,
            Value::None,
            Value::None,
            Value::U64(0),
            Value::U64(0)
        ]
    );
}

#[test]
fn a_rank_is_a_position_not_a_counter() {
    // The rank of ordinal 14 among the matching ones is 2, asked either
    // way: its index in the sorted list, or how many matching ordinals
    // precede it. Neither reads a visit order.
    let src = format!(
        "{ORDS}{}",
        concat!(
            "rank_by_position := vec_position_i32(ords, to_i64(14))\n",
            "rank_by_count := vec_count_below_i32(ords, to_i64(14))\n",
            "absent := vec_position_i32(ords, to_i64(7))\n",
            "below_absent := vec_count_below_i32(ords, to_i64(7))\n",
            "matches := vec_len_i32(ords)\n",
        )
    );
    assert_eq!(
        run(
            &src,
            &[
                "rank_by_position",
                "rank_by_count",
                "absent",
                "below_absent",
                "matches"
            ]
        ),
        // A value not in the list positions past the end (4, the
        // length), while the count below it is still meaningful.
        vec!["2", "2", "4", "1", "4"]
    );
}

#[test]
fn membership_and_set_comparisons_ignore_order_and_repetition() {
    let src = concat!(
        "input cycle: u64\n",
        "a := str_to_vec_i32(\"[1, 2, 3]\")\n",
        "b := str_to_vec_i32(\"[3, 2, 1, 1]\")\n",
        "c := str_to_vec_i32(\"[3, 4]\")\n",
        "has := vec_contains_i32(a, to_i64(2))\n",
        "hasnt := vec_contains_i32(a, to_i64(42))\n",
        "same := vec_set_eq_i32(a, b)\n",
        "differ := vec_set_eq_i32(a, c)\n",
        "overlap := vec_intersect_count_i32(a, c)\n",
        "overlap_dup := vec_intersect_count_i32(a, b)\n",
    );
    assert_eq!(
        run(
            src,
            &["has", "hasnt", "same", "differ", "overlap", "overlap_dup"]
        ),
        // `b` reorders `a` and repeats a value: still the same set, and
        // the overlap counts distinct values rather than pairs. A
        // membership or a set comparison is a truth value.
        vec!["true", "false", "true", "false", "1", "3"]
    );
}

#[test]
fn a_name_yields_the_number_in_its_tail() {
    let src = concat!(
        "input cycle: u64\n",
        "whole := str_to_u64(\"4242\")\n",
        "malformed := str_to_u64(\"4242x\")\n",
        "label := str_digit_suffix(\"label-17\")\n",
        "under := str_digit_suffix(\"profile_8\")\n",
        "embedded := str_digit_suffix(\"sift1m\")\n",
        "none := str_digit_suffix(\"plain\")\n",
    );
    use polydat::ast::Value;
    assert_eq!(
        run_values(
            src,
            &["whole", "malformed", "label", "under", "embedded", "none"]
        ),
        // A malformed whole-string parse is a miss, not a partial read,
        // and a miss is `None`, not a `0` a string could name. `sift1m`
        // ends in `m`, so it ends in no digit run.
        vec![
            Value::U64(4242),
            Value::None,
            Value::U64(17),
            Value::U64(8),
            Value::None,
            Value::None,
        ]
    );
}

#[test]
fn the_i64_forms_read_the_same_way() {
    let src = concat!(
        "input cycle: u64\n",
        "v := str_to_vec_i64(\"[10, 20, 30]\")\n",
        "n := vec_len_i64(v)\n",
        "at := vec_at_i64(v, 1)\n",
        "hi := vec_max_i64(v)\n",
        "lo := vec_min_i64(v)\n",
        "has := vec_contains_i64(v, to_i64(20))\n",
        "pos := vec_position_i64(v, to_i64(30))\n",
        "below := vec_count_below_i64(v, to_i64(25))\n",
        "same := vec_set_eq_i64(v, v)\n",
        "overlap := vec_intersect_count_i64(v, v)\n",
    );
    assert_eq!(
        run(
            src,
            &[
                "n", "at", "hi", "lo", "has", "pos", "below", "same", "overlap"
            ]
        ),
        vec!["3", "20", "30", "10", "true", "2", "2", "true", "3"]
    );
}

/// The two quantities the host asked a counter for, written as
/// functions of the list: the rank of a record among the matching
/// ones, and how many match. Same answer on every engine, because
/// neither reads an evaluation order.
#[test]
fn the_recall_audit_quantities_are_functions_of_the_list() {
    use polydat::{Engine, JitMode, Provenance};
    let src = concat!(
        "input cycle: u64\n",
        // The ordinals matching one label, and the query's own ordinal.
        "matching := str_to_vec_i32(\"[3, 9, 14, 20, 27]\")\n",
        "ordinal := to_i64(14)\n",
        "rank := vec_count_below_i32(matching, ordinal)\n",
        "cardinality := vec_len_i32(matching)\n",
    );
    for engine in [
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ] {
        let Ok(mut k) =
            polydat::dsl::compile(src, &polydat::dsl::CompileOptions::default().engine(engine))
        else {
            continue; // a build without the jit feature refuses native
        };
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("rank").as_u64(), 2, "{engine}");
        assert_eq!(k.pull("cardinality").as_u64(), 5, "{engine}");
    }
}

// ── float element access ────────────────────────────────────────────

/// A float vector read as a list: its length and one element, on every
/// engine. The tie case is the reason the nodes exist — two stored f32
/// distances that are equal stay equal through the exact widening to
/// f64, so `f64_eq` over two `vec_at_f32` reads is the stored-tie test
/// a ground-truth audit needs.
#[test]
fn a_float_vector_answers_its_length_and_elements() {
    use polydat::ast::{SliceArc, Value};
    let src = concat!(
        "input cycle: u64\n",
        "extern d: vec_f32\n",
        "extern w: vec_f64\n",
        "n := vec_len_f32(d)\n",
        "second := vec_at_f32(d, 1)\n",
        "third := vec_at_f32(d, 2)\n",
        "tie := f64_eq(vec_at_f32(d, 2), vec_at_f32(d, 3))\n",
        "no_tie := f64_eq(vec_at_f32(d, 1), vec_at_f32(d, 2))\n",
        "wn := vec_len_f64(w)\n",
        "wat := vec_at_f64(w, 1)\n",
    );
    // 0.1f32 is not 0.1f64: the read must widen the stored value, not
    // round-trip it through decimal text.
    let d = vec![1.0f32, 0.1, 84117.0, 84117.0];
    for engine in vec_eq_engines() {
        let asm = polydat::dsl::compile::compile_to_assembler(
            src,
            &polydat::dsl::compile::CompileOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
        let mut k = asm
            .compile(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        k.put_coordinates(&[0]);
        k.set_input("d", Value::VecF32(SliceArc::from_vec(d.clone())))
            .unwrap_or_else(|e| panic!("{engine}: set d: {e}"));
        k.set_input("w", Value::VecF64(SliceArc::from_vec(vec![0.5, 2.25])))
            .unwrap_or_else(|e| panic!("{engine}: set w: {e}"));
        assert_eq!(k.pull("n").as_u64(), 4, "{engine}");
        assert_eq!(k.pull("third").as_f64(), 84117.0, "{engine}");
        assert!(k.pull("tie").as_bool(), "{engine}");
        assert!(!k.pull("no_tie").as_bool(), "{engine}");
        assert_eq!(k.pull("wn").as_u64(), 2, "{engine}");
        assert_eq!(k.pull("wat").as_f64(), 2.25, "{engine}");
        assert_eq!(k.pull("second").as_f64(), f64::from(0.1f32), "{engine}");
    }
}

/// The narrow carriers answer their length and elements as the wide
/// ones do, a negative integer staying negative and an f16 element
/// widening exactly; and a parsed `vec_f32` holds the f32 nearest each
/// number, so `0.1` reads back as `0.1f32`, not as `0.1`.
#[test]
fn the_narrow_carriers_and_a_parsed_f32_list_answer_their_elements() {
    use polydat::ast::{SliceArc, Value};
    let src = concat!(
        "input cycle: u64\n",
        "extern h: vec_f16\n",
        "extern b: vec_i8\n",
        "extern s: vec_i16\n",
        "hn := vec_len_f16(h)\n",
        "hat := vec_at_f16(h, 1)\n",
        "bn := vec_len_i8(b)\n",
        "bat := vec_at_i8(b, 1)\n",
        "sn := vec_len_i16(s)\n",
        "sat := vec_at_i16(s, 0)\n",
        "f := str_to_vec_f32(\"[1.5, 0.1, 84117]\")\n",
        "fn_ := vec_len_f32(f)\n",
        "fat := vec_at_f32(f, 1)\n",
        "flast := vec_at_f32(f, 2)\n",
    );
    let half = |x: f32| polydat::half::f16::from_f32(x);
    for engine in vec_eq_engines() {
        let asm = polydat::dsl::compile::compile_to_assembler(
            src,
            &polydat::dsl::compile::CompileOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
        let mut k = asm
            .compile(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        k.put_coordinates(&[0]);
        k.set_input(
            "h",
            Value::VecF16(SliceArc::from_vec(vec![half(1.0), half(-0.375)])),
        )
        .unwrap_or_else(|e| panic!("{engine}: set h: {e}"));
        k.set_input("b", Value::VecI8(SliceArc::from_vec(vec![7, -128, 127])))
            .unwrap_or_else(|e| panic!("{engine}: set b: {e}"));
        k.set_input("s", Value::VecI16(SliceArc::from_vec(vec![-32768])))
            .unwrap_or_else(|e| panic!("{engine}: set s: {e}"));
        assert_eq!(k.pull("hn").as_u64(), 2, "{engine}");
        assert_eq!(k.pull("hat").as_f64(), -0.375, "{engine}");
        assert_eq!(k.pull("bn").as_u64(), 3, "{engine}");
        assert_eq!(k.pull("bat").as_i64(), -128, "{engine}");
        assert_eq!(k.pull("sn").as_u64(), 1, "{engine}");
        assert_eq!(k.pull("sat").as_i64(), -32768, "{engine}");
        assert_eq!(k.pull("fn_").as_u64(), 3, "{engine}");
        assert_eq!(k.pull("fat").as_f64(), f64::from(0.1f32), "{engine}");
        assert_eq!(k.pull("flast").as_f64(), 84117.0, "{engine}");
    }
}

#[test]
#[should_panic(expected = "str_to_vec_f32: element 1e300 is outside the f32 range")]
fn a_number_too_large_for_f32_is_refused_by_name() {
    run(
        "input cycle: u64\nout := str_to_vec_f32(\"[1e300]\")",
        &["out"],
    );
}

// ── vec_eq ──────────────────────────────────────────────────────────

/// An element past the end of a vector of every carrier, and of a list
/// of strings, is `None` on every engine that keeps one, and a read of
/// it fails by name on pure native, which keeps none. An empty string
/// at the index is a string.
#[test]
fn an_element_past_the_end_of_every_carrier_is_none() {
    use polydat::ast::{SliceArc, Value};
    let carriers: &[(&str, Value)] = &[
        (
            "f16",
            Value::VecF16(SliceArc::from_vec(vec![polydat::half::f16::from_f32(1.0)])),
        ),
        ("f32", Value::VecF32(SliceArc::from_vec(vec![1.0f32]))),
        ("f64", Value::VecF64(SliceArc::from_vec(vec![1.0]))),
        ("i8", Value::VecI8(SliceArc::from_vec(vec![1i8]))),
        ("i16", Value::VecI16(SliceArc::from_vec(vec![1i16]))),
        ("i32", Value::VecI32(SliceArc::from_vec(vec![1i32]))),
        ("i64", Value::VecI64(SliceArc::from_vec(vec![1i64]))),
        ("str", Value::VecStr(SliceArc::from_vec(vec!["".into()]))),
    ];
    for (ty, value) in carriers {
        let src = format!("input cycle: u64\nextern v: vec_{ty}\nat := vec_at_{ty}(v, cycle)\n");
        for engine in vec_eq_engines() {
            let mut k = polydat::dsl::compile(
                &src,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            k.set_input("v", value.clone())
                .unwrap_or_else(|e| panic!("{engine}: set v: {e}"));
            k.put_coordinates(&[0]);
            assert_ne!(k.pull("at"), Value::None, "{engine} {ty}: element 0");
            k.put_coordinates(&[1]);
            if matches!(engine, polydat::Engine::PureNative(_)) {
                let failed =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("at")));
                assert!(failed.is_err(), "{engine} {ty}: pure native read a None");
            } else {
                assert_eq!(k.pull("at"), Value::None, "{engine} {ty}: past the end");
            }
        }
    }
}

/// One engine of each kind: the interpreter, the closure tier, native,
/// and pure native when the build has the jit.
fn vec_eq_engines() -> Vec<polydat::Engine> {
    use polydat::{Engine, JitMode, Provenance};
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// Build `vec_eq_<ty>(a, b)` over two extern vectors on every engine
/// in every provenance mode it builds, pure native included when the
/// build has the jit, and check each `(label, a, b, expected)` case on
/// one kernel per engine, setting the externs anew for each case.
fn check_vec_eq(ty: &str, cases: &[(&str, polydat::ast::Value, polydat::ast::Value, bool)]) {
    use polydat::{Engine, Provenance};
    let src = format!(
        "input cycle: u64\n\
         extern a: vec_{ty}\n\
         extern b: vec_{ty}\n\
         out := vec_eq_{ty}(a, b)\n"
    );
    let mut engines = every_engine();
    if cfg!(feature = "jit") {
        engines.extend([
            Engine::PureNative(Provenance::Raw),
            Engine::PureNative(Provenance::PushPull),
        ]);
    }
    for engine in engines {
        let asm = polydat::dsl::compile::compile_to_assembler(
            &src,
            &polydat::dsl::compile::CompileOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
        let mut k = asm
            .compile(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        k.put_coordinates(&[0]);
        for (label, a, b, expected) in cases {
            k.set_input("a", a.clone())
                .unwrap_or_else(|e| panic!("{engine}: set a: {e}"));
            k.set_input("b", b.clone())
                .unwrap_or_else(|e| panic!("{engine}: set b: {e}"));
            assert_eq!(
                k.pull("out").to_display_string(),
                expected.to_string(),
                "{engine}: vec_eq_{ty} {label}"
            );
        }
    }
}

/// The cases every carrier answers, over three elements of its type
/// built from small integers.
fn common_cases<T: Copy>(
    wrap: fn(Vec<T>) -> polydat::ast::Value,
    of: fn(i8) -> T,
) -> Vec<(&'static str, polydat::ast::Value, polydat::ast::Value, bool)> {
    let v = |xs: &[i8]| wrap(xs.iter().map(|x| of(*x)).collect());
    vec![
        ("equal", v(&[1, 2, 3]), v(&[1, 2, 3]), true),
        ("differing element", v(&[1, 2, 3]), v(&[1, 7, 3]), false),
        ("reordered", v(&[1, 2, 3]), v(&[3, 2, 1]), false),
        ("longer", v(&[1, 2, 3]), v(&[1, 2, 3, 4]), false),
        ("shorter", v(&[1, 2, 3]), v(&[1, 2]), false),
        ("empty vs non-empty", v(&[]), v(&[1]), false),
        ("empty vs empty", v(&[]), v(&[]), true),
    ]
}

/// The float cases: elements compare as IEEE numbers, as `f64_eq`
/// compares them, so `-0.0` equals `0.0` and a NaN equals nothing,
/// whatever its payload, itself included.
fn float_cases<T: Copy>(
    wrap: fn(Vec<T>) -> polydat::ast::Value,
    of: fn(i8) -> T,
    neg_zero: T,
    nan: T,
    other_nan: T,
) -> Vec<(&'static str, polydat::ast::Value, polydat::ast::Value, bool)> {
    let mut cases = common_cases(wrap, of);
    let with = |x: T| wrap(vec![of(1), x]);
    cases.extend([
        ("-0.0 vs 0.0", with(neg_zero), with(of(0)), true),
        ("0.0 vs -0.0", with(of(0)), with(neg_zero), true),
        ("-0.0 vs -0.0", with(neg_zero), with(neg_zero), true),
        (
            "a lone -0.0 vs 0.0",
            wrap(vec![neg_zero]),
            wrap(vec![of(0)]),
            true,
        ),
        (
            "-0.0 vs a longer list",
            wrap(vec![neg_zero]),
            wrap(vec![of(0), of(0)]),
            false,
        ),
        ("NaN vs the same NaN", with(nan), with(nan), false),
        ("NaN vs another payload", with(nan), with(other_nan), false),
        ("NaN vs a number", with(nan), with(of(1)), false),
        (
            "a lone NaN vs itself",
            wrap(vec![nan]),
            wrap(vec![nan]),
            false,
        ),
        (
            "NaN vs a longer list",
            wrap(vec![nan]),
            wrap(vec![nan, nan]),
            false,
        ),
        ("NaN vs empty", wrap(vec![nan]), wrap(vec![]), false),
    ]);
    cases
}

#[test]
fn vec_eq_f32_compares_as_ieee_numbers() {
    use polydat::ast::{SliceArc, Value};
    let (nan, other) = (f32::from_bits(0x7fc0_0000), f32::from_bits(0x7fc0_0001));
    assert!(nan.is_nan() && other.is_nan());
    check_vec_eq(
        "f32",
        &float_cases(
            |v| Value::VecF32(SliceArc::from_vec(v)),
            f32::from,
            -0.0,
            nan,
            other,
        ),
    );
}

#[test]
fn vec_eq_f64_compares_as_ieee_numbers() {
    use polydat::ast::{SliceArc, Value};
    let (nan, other) = (
        f64::from_bits(0x7ff8_0000_0000_0000),
        f64::from_bits(0x7ff8_0000_0000_0001),
    );
    assert!(nan.is_nan() && other.is_nan());
    check_vec_eq(
        "f64",
        &float_cases(
            |v| Value::VecF64(SliceArc::from_vec(v)),
            f64::from,
            -0.0,
            nan,
            other,
        ),
    );
}

#[test]
fn vec_eq_f16_compares_as_ieee_numbers() {
    use polydat::ast::{SliceArc, Value};
    use polydat::half::f16;
    let (nan, other) = (f16::from_bits(0x7e00), f16::from_bits(0x7e01));
    assert!(nan.is_nan() && other.is_nan());
    check_vec_eq(
        "f16",
        &float_cases(
            |v| Value::VecF16(SliceArc::from_vec(v)),
            |x| f16::from_f32(f32::from(x)),
            f16::NEG_ZERO,
            nan,
            other,
        ),
    );
}

#[test]
fn vec_eq_integer_forms_compare_values() {
    use polydat::ast::{SliceArc, Value};
    check_vec_eq(
        "i8",
        &common_cases(|v| Value::VecI8(SliceArc::from_vec(v)), |x| x),
    );
    check_vec_eq(
        "i16",
        &common_cases(|v| Value::VecI16(SliceArc::from_vec(v)), i16::from),
    );
    check_vec_eq(
        "i32",
        &common_cases(|v| Value::VecI32(SliceArc::from_vec(v)), i32::from),
    );
    check_vec_eq(
        "i64",
        &common_cases(|v| Value::VecI64(SliceArc::from_vec(v)), i64::from),
    );
}

/// Equality is order-sensitive where `vec_set_eq_i32` is not: the same
/// set in another order is a different vector.
#[test]
fn vec_eq_differs_from_set_equality_on_order() {
    let src = concat!(
        "input cycle: u64\n",
        "a := str_to_vec_i32(\"[1, 2, 3]\")\n",
        "b := str_to_vec_i32(\"[3, 2, 1]\")\n",
        "same_set := vec_set_eq_i32(a, b)\n",
        "same_vec := vec_eq_i32(a, b)\n",
        "self_eq := vec_eq_i32(a, a)\n",
    );
    assert_eq!(
        run(src, &["same_set", "same_vec", "self_eq"]),
        vec!["true", "false", "true"]
    );
}

// ── every list family on every carrier ──────────────────────────────

/// One vector carrier: its type name, whether its elements read as
/// `f64` (else `i64`), and how a list of small numbers becomes its
/// value.
struct Lane {
    ty: &'static str,
    float: bool,
    list: fn(&[f64]) -> polydat::ast::Value,
}

/// The seven carriers.
fn lanes() -> Vec<Lane> {
    use polydat::ast::{SliceArc, Value};
    use polydat::half::f16;
    vec![
        Lane {
            ty: "i8",
            float: false,
            list: |xs| Value::VecI8(SliceArc::from_vec(xs.iter().map(|x| *x as i8).collect())),
        },
        Lane {
            ty: "i16",
            float: false,
            list: |xs| Value::VecI16(SliceArc::from_vec(xs.iter().map(|x| *x as i16).collect())),
        },
        Lane {
            ty: "i32",
            float: false,
            list: |xs| Value::VecI32(SliceArc::from_vec(xs.iter().map(|x| *x as i32).collect())),
        },
        Lane {
            ty: "i64",
            float: false,
            list: |xs| Value::VecI64(SliceArc::from_vec(xs.iter().map(|x| *x as i64).collect())),
        },
        Lane {
            ty: "f16",
            float: true,
            list: |xs| {
                Value::VecF16(SliceArc::from_vec(
                    xs.iter().map(|x| f16::from_f64(*x)).collect(),
                ))
            },
        },
        Lane {
            ty: "f32",
            float: true,
            list: |xs| Value::VecF32(SliceArc::from_vec(xs.iter().map(|x| *x as f32).collect())),
        },
        Lane {
            ty: "f64",
            float: true,
            list: |xs| Value::VecF64(SliceArc::from_vec(xs.to_vec())),
        },
    ]
}

impl Lane {
    /// The scalar type an element and the asked-for value `x` read as.
    fn wide(&self) -> &'static str {
        if self.float { "f64" } else { "i64" }
    }

    /// `x` as a value of the carrier's wide scalar.
    fn scalar(&self, x: f64) -> polydat::ast::Value {
        if self.float {
            polydat::ast::Value::F64(x)
        } else {
            polydat::ast::Value::I64(x as i64)
        }
    }

    /// Every list family over the extern lists `a`, `b` and the extern
    /// `x`, at the index `cycle`.
    fn program(&self) -> String {
        let (t, w) = (self.ty, self.wide());
        let lists = format!("extern a: vec_{t}\nextern b: vec_{t}\nextern x: {w}\n");
        self.families(&lists)
    }

    /// [`Lane::program`] over lists parsed from text externs that have
    /// a value when the program is built, so each node is placed as it
    /// is for a value.
    fn placed_program(&self) -> String {
        let parse = |text: &str| match self.ty {
            "i8" | "i16" => format!("__vec_i32_to_vec_{}(str_to_vec_i32({text}))", self.ty),
            "f16" => format!("__vec_f32_to_vec_f16(str_to_vec_f32({text}))"),
            t => format!("str_to_vec_{t}({text})"),
        };
        let lists = format!(
            "extern s: str = \"[1, 2]\"\nextern r: str = \"[2]\"\nextern x: {} = 1\n\
             a := {}\nb := {}\n",
            self.wide(),
            parse("s"),
            parse("r")
        );
        self.families(&lists)
    }

    /// Every list family over `a`, `b` and `x`, which `lists` declares.
    fn families(&self, lists: &str) -> String {
        let t = self.ty;
        format!(
            "input cycle: u64\n\
             {lists}\
             len := vec_len_{t}(a)\n\
             at := vec_at_{t}(a, cycle)\n\
             lo := vec_min_{t}(a)\n\
             hi := vec_max_{t}(a)\n\
             has := vec_contains_{t}(a, x)\n\
             pos := vec_position_{t}(a, x)\n\
             below := vec_count_below_{t}(a, x)\n\
             both := vec_intersect_count_{t}(a, b)\n\
             same_set := vec_set_eq_{t}(a, b)\n\
             same := vec_eq_{t}(a, b)\n"
        )
    }
}

/// The outputs of [`Lane::program`], in the order [`ListCase::want`]
/// gives them.
const LIST_OUTPUTS: [&str; 10] = [
    "len", "at", "lo", "hi", "has", "pos", "below", "both", "same_set", "same",
];

/// A case of [`Lane::program`]: the lists, the value asked about, the
/// index read, and what the outputs answer. `at`, `lo` and `hi` are
/// `None` where no element exists; `counts` is `has`, `pos`, `below`,
/// `both` and `same_set`, where `has` and `same_set`, truth values,
/// are written `1` for `true` and `0` for `false`.
struct ListCase {
    label: &'static str,
    a: Vec<f64>,
    b: Vec<f64>,
    x: f64,
    cycle: u64,
    at: Option<f64>,
    lo: Option<f64>,
    hi: Option<f64>,
    counts: [u64; 5],
    same: bool,
}

impl ListCase {
    /// What each of [`LIST_OUTPUTS`] answers on `lane`.
    fn want(&self, lane: &Lane) -> Vec<polydat::ast::Value> {
        use polydat::ast::Value;
        let elem = |v: Option<f64>| v.map_or(Value::None, |x| lane.scalar(x));
        let mut want = vec![
            Value::U64(self.a.len() as u64),
            elem(self.at),
            elem(self.lo),
            elem(self.hi),
        ];
        // `has` and `same_set` answer a `bool`; the rest are counts.
        want.extend(self.counts.iter().enumerate().map(|(i, &n)| {
            if i == 0 || i == 4 {
                Value::Bool(n == 1)
            } else {
                Value::U64(n)
            }
        }));
        want.push(Value::Bool(self.same));
        want
    }
}

/// Two values the same: equal, or two floats with the same bits, or
/// two NaNs.
fn same_value(a: &polydat::ast::Value, b: &polydat::ast::Value) -> bool {
    use polydat::ast::Value;
    match (a, b) {
        (Value::F64(x), Value::F64(y)) => (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

/// The cases every carrier answers.
fn common_list_cases() -> Vec<ListCase> {
    vec![
        ListCase {
            label: "a list with a repeat",
            a: vec![3.0, -1.0, 7.0, 3.0],
            b: vec![7.0, -1.0, 3.0],
            x: 3.0,
            cycle: 1,
            at: Some(-1.0),
            lo: Some(-1.0),
            hi: Some(7.0),
            counts: [1, 0, 1, 3, 1],
            same: false,
        },
        ListCase {
            label: "a value the list does not hold",
            a: vec![3.0, -1.0, 7.0, 3.0],
            b: vec![3.0, 7.0, 9.0],
            x: 5.0,
            cycle: 4,
            at: None,
            lo: Some(-1.0),
            hi: Some(7.0),
            counts: [0, 4, 3, 2, 0],
            same: false,
        },
        ListCase {
            label: "two empty lists",
            a: vec![],
            b: vec![],
            x: 0.0,
            cycle: 0,
            at: None,
            lo: None,
            hi: None,
            counts: [0, 0, 0, 0, 1],
            same: true,
        },
        ListCase {
            label: "a list against an empty one",
            a: vec![1.0],
            b: vec![],
            x: 1.0,
            cycle: 0,
            at: Some(1.0),
            lo: Some(1.0),
            hi: Some(1.0),
            counts: [1, 0, 0, 0, 0],
            same: false,
        },
    ]
}

/// The float cases: a NaN equals nothing and is the least and the
/// greatest of a list holding it, and `-0.0` equals `0.0` and is below
/// it.
fn float_list_cases() -> Vec<ListCase> {
    let nan = f64::NAN;
    vec![
        ListCase {
            label: "a NaN element and a NaN asked for",
            a: vec![0.0, nan, -0.0, 2.0],
            b: vec![nan],
            x: nan,
            cycle: 1,
            at: Some(nan),
            lo: Some(nan),
            hi: Some(nan),
            counts: [0, 4, 0, 0, 0],
            same: false,
        },
        ListCase {
            label: "a list holding a NaN against itself",
            a: vec![1.0, nan],
            b: vec![1.0, nan],
            x: 1.0,
            cycle: 0,
            at: Some(1.0),
            lo: Some(nan),
            hi: Some(nan),
            counts: [1, 0, 0, 1, 0],
            same: false,
        },
        ListCase {
            label: "NaN elements below nothing",
            a: vec![nan, -1.0, 5.0],
            b: vec![5.0, -1.0],
            x: 0.0,
            cycle: 2,
            at: Some(5.0),
            lo: Some(nan),
            hi: Some(nan),
            counts: [0, 3, 1, 2, 0],
            same: false,
        },
        ListCase {
            label: "0.0 then -0.0",
            a: vec![0.0, -0.0],
            b: vec![-0.0],
            x: 0.0,
            cycle: 1,
            at: Some(-0.0),
            lo: Some(-0.0),
            hi: Some(0.0),
            counts: [1, 0, 0, 1, 1],
            same: false,
        },
        ListCase {
            label: "-0.0 then 0.0, asked for -0.0",
            a: vec![-0.0, 0.0],
            b: vec![0.0, -0.0],
            x: -0.0,
            cycle: 0,
            at: Some(-0.0),
            lo: Some(-0.0),
            hi: Some(0.0),
            counts: [1, 0, 0, 1, 1],
            same: true,
        },
    ]
}

/// Every engine in every provenance mode it builds, the interpreter
/// with cones off, on and forced.
fn every_engine() -> Vec<polydat::Engine> {
    use polydat::{Engine, JitMode, Provenance};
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
        all.push(Engine::Interpreter(JitMode::Force));
        // Native has no push-only kernel (engines.md §4).
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
    }
    all
}

/// The text of a list as JSON, which `str_to_vec_*` parses: integers
/// for an integer carrier, and floats with their sign for a float one.
fn list_text(lane: &Lane, xs: &[f64]) -> polydat::ast::Value {
    let items: Vec<String> = xs
        .iter()
        .map(|x| {
            if lane.float {
                format!("{x:?}")
            } else {
                format!("{}", *x as i64)
            }
        })
        .collect();
    polydat::ast::Value::Str(format!("[{}]", items.join(", ")).into())
}

/// Every list family answers the same on every carrier, engine and
/// provenance mode: a count of nothing is `0`, an element that does
/// not exist is `None`, and float elements compare as IEEE numbers,
/// `vec_eq` included.
///
/// Each case runs twice: over extern lists, which every case can set
/// (a NaN included) and which a node reading one that is unset at
/// build runs outside native code for; and, for each case whose lists
/// have a text, over lists parsed from text externs that have a value
/// at build, so native engines run the nodes in native code.
#[test]
fn every_list_family_answers_alike_on_every_carrier_and_engine() {
    for lane in lanes() {
        let mut cases = common_list_cases();
        if lane.float {
            cases.extend(float_list_cases());
        }
        let all: Vec<&ListCase> = cases.iter().collect();
        check_list_cases(&lane, &lane.program(), &all, |k, case| {
            k.set_input("a", (lane.list)(&case.a))?;
            k.set_input("b", (lane.list)(&case.b))
        });
        // JSON has no NaN.
        let textual: Vec<&ListCase> = cases
            .iter()
            .filter(|case| !case.a.iter().chain(&case.b).any(|x| x.is_nan()))
            .collect();
        check_list_cases(&lane, &lane.placed_program(), &textual, |k, case| {
            k.set_input("s", list_text(&lane, &case.a))?;
            k.set_input("r", list_text(&lane, &case.b))
        });
    }
}

/// Run `cases` through `src` on every engine, setting each case's lists
/// with `set_lists` and its `x`, and check every output.
fn check_list_cases(
    lane: &Lane,
    src: &str,
    cases: &[&ListCase],
    set_lists: impl Fn(&mut dyn polydat::Kernel, &ListCase) -> Result<(), polydat::kernel::WriteError>,
) {
    let t = lane.ty;
    for engine in every_engine() {
        let mut k =
            polydat::dsl::compile(src, &polydat::dsl::CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for (step, case) in cases.iter().enumerate() {
            set_lists(k.as_mut(), case)
                .unwrap_or_else(|e| panic!("{engine} {t}: set the lists: {e}"));
            k.set_input("x", lane.scalar(case.x))
                .unwrap_or_else(|e| panic!("{engine} {t}: set x: {e}"));
            k.put_coordinates(&[case.cycle]);
            let want = case.want(lane);
            // Forwards and backwards on alternate cases, so an output
            // read before or after the ones sharing its inputs answers
            // alike.
            let order: Vec<usize> = if step % 2 == 0 {
                (0..LIST_OUTPUTS.len()).collect()
            } else {
                (0..LIST_OUTPUTS.len()).rev().collect()
            };
            for i in order {
                let name = LIST_OUTPUTS[i];
                let got = k.pull(name);
                assert!(
                    same_value(&got, &want[i]),
                    "{engine} vec_{t} {}: {name} is {got:?}, want {:?}\n{src}",
                    case.label,
                    want[i]
                );
            }
        }
    }
}

/// An integer asked about that the carrier cannot hold is in no list
/// of it: it is compared as the `i64` it is, never wrapped into the
/// carrier's range.
#[test]
fn a_value_outside_an_integer_carrier_is_in_no_list_of_it() {
    use polydat::ast::Value;
    let narrow = lanes()
        .into_iter()
        .filter(|lane| !lane.float && lane.ty != "i64");
    for (lane, x) in narrow.zip([256 + 44, 65536 + 44, (1i64 << 32) + 44]) {
        let t = lane.ty;
        let src = format!(
            "input cycle: u64\nextern a: vec_{t}\nextern x: i64\n\
             has := vec_contains_{t}(a, x)\npos := vec_position_{t}(a, x)\n\
             below := vec_count_below_{t}(a, x)\n"
        );
        for engine in every_engine() {
            let mut k = polydat::dsl::compile(
                &src,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            k.set_input("a", (lane.list)(&[44.0, 1.0])).unwrap();
            k.set_input("x", Value::I64(x)).unwrap();
            k.put_coordinates(&[0]);
            assert_eq!(k.pull("has"), Value::Bool(false), "{engine} {t}");
            assert_eq!(k.pull("pos"), Value::U64(2), "{engine} {t}");
            assert_eq!(k.pull("below"), Value::U64(2), "{engine} {t}");
        }
    }
}

/// Every list node runs in native code, as `vec_at_i32` does: on
/// native in a native segment, and on the interpreter in a cone.
#[test]
fn every_list_node_runs_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    use polydat::{Engine, JitMode, Provenance};
    for lane in lanes() {
        let (t, src) = (lane.ty, lane.placed_program());
        for engine in [
            Engine::Native(Provenance::Auto),
            Engine::Native(Provenance::Raw),
            Engine::Interpreter(JitMode::Force),
        ] {
            let k = polydat::dsl::compile(
                &src,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            let regions = k.regions();
            for name in LIST_OUTPUTS {
                let (_, region) = regions
                    .region_of_output(name)
                    .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
                assert_eq!(
                    region.kind,
                    polydat::RegionKind::NativeSegment,
                    "{engine} vec_{t}: `{name}` is not in native code: {region:?}"
                );
                let node = region
                    .nodes
                    .iter()
                    .find(|node| node.names.iter().any(|n| n == name))
                    .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
                assert_eq!(node.not_native, None, "{engine} vec_{t}: `{name}`");
            }
        }
    }
}

/// Pure native keeps no `None`: the least, the greatest and the first
/// element of an empty list fail there by name, on every carrier, and
/// answer as on every engine when the list has an element.
#[test]
fn pure_native_refuses_the_extremes_of_an_empty_list_by_name() {
    if !cfg!(feature = "jit") {
        return;
    }
    let engine = polydat::Engine::PureNative(polydat::Provenance::Auto);
    for lane in lanes() {
        let t = lane.ty;
        for (node, args) in [("vec_min", "a"), ("vec_max", "a"), ("vec_at", "a, cycle")] {
            let src = format!("input cycle: u64\nextern a: vec_{t}\nout := {node}_{t}({args})\n");
            let mut k = polydat::dsl::compile(
                &src,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{e}\n{src}"));
            k.set_input("a", (lane.list)(&[2.0])).unwrap();
            k.put_coordinates(&[0]);
            let got = k.pull("out");
            assert!(same_value(&got, &lane.scalar(2.0)), "{node}_{t}: {got:?}");
            k.set_input("a", (lane.list)(&[])).unwrap();
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("out")))
                .expect_err("pure native cannot answer None");
            let text = failure
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(
                text.contains(&format!("{node}_{t} answered None")),
                "{text}"
            );
        }
    }
}

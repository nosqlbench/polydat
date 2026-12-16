// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The statement language's types at every place a value meets one, on
//! every engine (polydat_grammar.md §2, §4, §5.2, §7, §8, §10, §12, §13,
//! §18.1; type_system.md §3; module_system.md §4; none_semantics.md
//! Rule 2):
//!
//! - a literal argument takes the type of the port or parameter it
//!   reaches, a negated integer is an `i64`, and one out of range is
//!   refused;
//! - a call's arguments are matched to its parameters by one rule, for a
//!   library node and a module;
//! - `true` and `false` are `bool` literals everywhere, and no number is
//!   a `bool`;
//! - a name read and declared nowhere is an input;
//! - comparisons read one table, in a statement and a predicate;
//! - converting to `bool` is the truth rule, never implied;
//! - one widening relation holds at every typed boundary;
//! - a list literal is a constant typed list;
//! - no refusal shows a Rust form of a type, a value or the syntax tree.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The interpreter under each cone mode, the closure tier and native in
/// every provenance mode each has, and pure native where the build has
/// it.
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
        // Native has no push-only kernel.
        if mode != Provenance::Push && cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

/// The value of `name` in `src` at cycle `cycle`, the same on every
/// engine, as JSON, so a list compares by its elements whatever its
/// carrier.
fn value(src: &str, cycle: u64, name: &str) -> serde_json::Value {
    value_on(&engines(), src, cycle, name)
}

/// [`value`] on the engines that carry a `None`: every one but pure
/// native, which refuses to read an extern with no value.
fn value_over_none(src: &str, cycle: u64, name: &str) -> serde_json::Value {
    let carrying: Vec<Engine> = engines()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
        .collect();
    value_on(&carrying, src, cycle, name)
}

/// [`value`] on `engines`.
fn value_on(engines: &[Engine], src: &str, cycle: u64, name: &str) -> serde_json::Value {
    let mut first: Option<serde_json::Value> = None;
    for &engine in engines {
        let mut k: Box<dyn Kernel> = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        // A program with no coordinate (one that reads only externs)
        // takes no value.
        k.put_coordinates(&[cycle][..k.coord_slots().min(1)]);
        // Read by the output's declared type, so an `f32` is its number
        // and not its bit pattern.
        let ty = k.output_type(name).expect("the output");
        let got = polydat::derive_support::DeclaredValue::new(k.pull(name), ty)
            .into_untyped()
            .to_json_value();
        match &first {
            None => first = Some(got),
            Some(want) => assert_eq!(&got, want, "{engine}: `{name}`\n{src}"),
        }
    }
    first.expect("an engine")
}

/// The type `name` has in `src`, the same on every engine.
fn type_of(src: &str, name: &str) -> String {
    let mut first: Option<String> = None;
    for engine in engines() {
        let k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let ty = k
            .output_type(name)
            .unwrap_or_else(|| panic!("{engine}: no output `{name}`"))
            .to_keyword()
            .to_string();
        match &first {
            None => first = Some(ty),
            Some(want) => assert_eq!(&ty, want, "{engine}: `{name}`\n{src}"),
        }
    }
    first.expect("an engine")
}

/// The text `src` is refused with, the same on every engine.
fn refusal(src: &str) -> String {
    let mut first: Option<String> = None;
    for engine in engines() {
        let text = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => e.to_string(),
        };
        match &first {
            None => first = Some(text),
            Some(want) => assert_eq!(&text, want, "{engine}\n{src}"),
        }
    }
    first.expect("an engine")
}

/// [`refusal`], holding the text to contain `part`.
fn refused(src: &str, part: &str) -> String {
    let text = refusal(src);
    assert!(text.contains(part), "want `{part}` in: {text}\n{src}");
    text
}

const PRELUDE: &str = "input cycle: u64\n\
                       extern u: u64 = 7\n\
                       extern n8: u8 = 5\n\
                       extern i: i64 = -3\n\
                       extern f: f64 = 2.5\n\
                       extern nan: f64 = \"nan\"\n\
                       extern s: str = \"ab\"\n\
                       extern j: json = \"[1,2]\"\n\
                       extern k: json = \"[1.0,2]\"\n\
                       extern by: bytes = \"7879\"\n\
                       extern b: bool = true\n\
                       extern vi: vec_i32 = \"[1,2,3]\"\n\
                       extern vf: vec_f64 = \"[1.0,2.0]\"\n\
                       extern vs: vec_str = \"[\\\"p\\\",\\\"q\\\"]\"\n";

/// `PRELUDE` with `body` after it.
fn with(body: &str) -> String {
    format!("{PRELUDE}{body}")
}

/// A negated integer literal is an `i64` in a call's argument as in a
/// binding (T-Neg), and a literal takes the type of the port it reaches
/// where it is a value of it (T-LitArg): an `i64` port takes `2` and
/// `-2` as `i64`s, an `f64` port `2` as `2.0`; one out of the port's
/// range is refused in the words of the range refusal (L1, L2).
#[test]
fn a_literal_argument_takes_its_ports_type() {
    assert_eq!(value(&with("r := type_of(-2)\n"), 0, "r"), "i64");
    assert_eq!(value(&with("r := printf(\"{}\", -2)\n"), 0, "r"), "-2");
    assert_eq!(value(&with("r := i64_add(i, -2)\n"), 0, "r"), -5);
    assert_eq!(value(&with("r := i64_add(i, 2)\n"), 0, "r"), -1);
    assert_eq!(value(&with("r := min_i64(i, 2)\n"), 0, "r"), -3);
    assert_eq!(value(&with("r := vec_position_i32(vi, 2)\n"), 0, "r"), 1);
    assert_eq!(value(&with("r := pow(f, 2)\n"), 0, "r"), 6.25);
    assert_eq!(value(&with("r := default_or(i, -2)\n"), 0, "r"), -3);
    assert_eq!(type_of(&with("r := i64_add(i, 2)\n"), "r"), "i64");
    refused(
        &with("r := hash(-2)\n"),
        "`hash`: the literal -2 is no value of its u64 parameter `input`: value -2 out of u64 \
         range",
    );
    refused(
        &with("r := i64_add(i, 9223372036854775808)\n"),
        "the literal 9223372036854775808 is no value of its i64 parameter `b`: value \
         9223372036854775808 out of i64 range",
    );
    // A literal of another kind keeps its own type, which the port
    // converts or refuses.
    refused(
        &with("r := hash(2.5)\n"),
        "cannot connect f64 output to u64 input",
    );
}

/// A call's arguments are matched to its parameters by one rule: an
/// argument past the parameters, an unknown name and a parameter given
/// twice are refused in one format, for a library node and a module
/// alike, and a name fills its own parameter (L3).
#[test]
fn every_call_matches_its_arguments_by_one_rule() {
    refused(
        &with("r := to_f64(u, 2)\n"),
        "`to_f64` takes 1 argument (`input`), and got 2",
    );
    refused(
        &with("r := u64_add(u, 1, 2)\n"),
        "`u64_add` takes 2 arguments (`a`, `b`), and got 3",
    );
    refused(
        &with("r := unfair_coin(cycle, 0.9, 7)\n"),
        "`unfair_coin` takes 2 arguments (`input`, `p`), and got 3",
    );
    refused(
        &with("r := to_f64(bogus: u)\n"),
        "`to_f64` has no parameter named `bogus`; its parameters are `input`",
    );
    refused(
        &with("r := unfair_coin(cycle, input: u)\n"),
        "`unfair_coin`: the parameter `input` is given twice",
    );
    refused(
        &with("r := if(b, 1)\n"),
        "`if` takes 3 arguments (`cond`, `then`, `else`), and `else` is not given",
    );
    // A name fills its own parameter, wherever it stands.
    for cycle in 0..4 {
        assert_eq!(
            value(&with("r := unfair_coin(p: 0.5, cycle)\n"), cycle, "r"),
            value(&with("r := unfair_coin(cycle, 0.5)\n"), cycle, "r"),
        );
    }
    let module = "m(x: u64) -> (o: u64) := { o := x + 1 }\n";
    refused(
        &with(&format!("{module}r := m(u, 2)\n")),
        "`m` takes 1 argument (`x`), and got 2",
    );
    refused(
        &with(&format!("{module}r := m(y: u)\n")),
        "`m` has no parameter named `y`; its parameters are `x`",
    );
    assert_eq!(value(&with(&format!("{module}r := m(x: u)\n")), 0, "r"), 8);
}

/// `true` and `false` are `bool` literals wherever they are written,
/// and a `bool` takes them and no number, in a default, an initializer,
/// a constant parameter and an argument (L4).
#[test]
fn true_and_false_are_bool_literals_everywhere() {
    assert_eq!(value(&with("r := true\n"), 0, "r"), true);
    assert_eq!(value(&with("const e := false\nr := e\n"), 0, "r"), false);
    assert_eq!(
        value(&with("r := if(cycle > 1, true, false)\n"), 2, "r"),
        true
    );
    assert_eq!(value(&with("r := true && b\n"), 0, "r"), true);
    assert_eq!(value(&with("r := const_bool(true)\n"), 0, "r"), true);
    assert_eq!(
        value(
            &with("mb(x: bool) -> (o: bool) := { o := x }\nr := mb(false)\n"),
            0,
            "r"
        ),
        false
    );
    assert_eq!(
        value(&with("tile t : json := { \"c\": ${true} }\n"), 0, "t"),
        "{ \"c\": true }"
    );
    assert_eq!(
        value(&with("shared c: bool := true\nr := c\n"), 0, "r"),
        true
    );
    // Text is a host's, and the catalog reads `1` and `true` in it.
    assert_eq!(value("extern c: bool = \"1\"\nr := c\n", 0, "r"), true);
    refused(
        "extern c: bool = 1\nr := c\n",
        "an integer literal is not a value of type bool",
    );
    refused(
        "shared c: bool := 1\n",
        "an integer literal is not a value of type bool",
    );
    refused(
        "r := const_bool(1)\n",
        "const_bool: value expects bool, got integer 1",
    );
    refused(
        &with("mb(x: bool) -> (o: bool) := { o := x }\nr := mb(1)\n"),
        "its parameter `x` is bool, and an integer literal is not a value of type bool",
    );
    // Neither is a name.
    let parse = polydat::dsl::lexer::lex("true := 1\n").and_then(polydat::dsl::parser::parse);
    assert!(
        parse
            .unwrap_err()
            .contains("`true` is a boolean literal, not a name"),
        "`true` is no name"
    );
}

/// A name read and declared nowhere is an input the host writes, whether
/// or not the program declares others; under `strict` it is refused,
/// naming it (L5).
#[test]
fn an_undeclared_name_is_an_input() {
    for src in ["y := hash(foo)\n", "input cycle: u64\ny := hash(foo)\n"] {
        for engine in engines() {
            let k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert!(
                k.input_names().iter().any(|n| n == "foo"),
                "{engine}: {:?}",
                k.input_names()
            );
        }
        let options = CompileOptions::default().strict(true);
        let err = compile(
            &format!("input cycle: u64\n{src}"),
            &options.clone().engine(Engine::Interpreter(JitMode::Off)),
        )
        .err()
        .expect("strict refuses an undeclared name");
        assert!(
            err.to_string().contains("`foo` is read and not declared"),
            "{err}"
        );
    }
}

/// A statement and a predicate compare by one table: values of one kind
/// by value, a string by its bytes in both; values of two kinds never
/// equal, refused in a statement and unequal in a predicate (L6).
#[test]
fn statements_and_predicates_compare_by_one_table() {
    assert_eq!(value(&with("r := s < \"b\"\n"), 0, "r"), true);
    assert_eq!(value(&with("r := s >= \"ab\"\n"), 0, "r"), true);
    assert_eq!(value(&with("r := s == \"ab\"\n"), 0, "r"), true);
    assert_eq!(value(&with("r := \"B\" < \"a\"\n"), 0, "r"), true);
    refused(
        &with("r := \"7\" == 7\n"),
        "`(\"7\" == 7)` compares a str with a u64: values of two kinds are never equal",
    );
    refused(&with("r := b == 1\n"), "compares a bool with a u64");
    refused(
        &with("r := s < 5\n"),
        "a string and a number have no order between them",
    );
    // The predicate's table is the statement's.
    let src = "input cycle: u64\n\
               for w in \"x\", \"y\", \"z\" where {w} < \"y\" {\n    o := w\n}\n\
               for v in \"x\", \"7\" where {v} != 7 {\n    p := v\n}\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        let traversals = k.traversals();
        assert_eq!(traversals.len(), 2, "{engine}");
    }
    let keeps = |text: &str, w: Value| {
        polydat::iteration::comprehension::predicate::CompiledPredicate::new(text)
            .keeps(
                &vec![("w".to_string(), w)],
                &polydat::kernel::interp::NoScope::new(),
            )
            .unwrap()
    };
    assert!(keeps("{w} < \"y\"", Value::Str("x".into())));
    assert!(!keeps("{w} < \"y\"", Value::Str("z".into())));
    assert!(!keeps("{w} == 7", Value::Str("7".into())));
    assert!(keeps("{w} != 7", Value::Str("7".into())));
    assert!(!keeps("{w} == 1", Value::Bool(true)));
}

/// `==` and `!=` over JSON, bytes and lists compare by value, a float
/// element as an IEEE number; `if` over two branches of such a type is
/// a select that carries it; an ordering of them is refused (L7).
#[test]
fn json_bytes_and_lists_compare_and_select_by_value() {
    assert_eq!(value(&with("r := j == k\n"), 0, "r"), true);
    assert_eq!(value(&with("r := j != k\n"), 0, "r"), false);
    assert_eq!(value(&with("r := j == to_json(u)\n"), 0, "r"), false);
    assert_eq!(value(&with("r := by == by\n"), 0, "r"), true);
    assert_eq!(value(&with("r := by != from_hex(\"78\")\n"), 0, "r"), true);
    assert_eq!(value(&with("r := vi == vi\n"), 0, "r"), true);
    assert_eq!(value(&with("r := vf != vf\n"), 0, "r"), false);
    assert_eq!(value(&with("r := vs == vs\n"), 0, "r"), true);
    assert_eq!(
        value(&with("r := if(cycle > 1, j, to_json(u))\n"), 2, "r"),
        serde_json::json!([1, 2])
    );
    assert_eq!(
        value(&with("r := if(cycle > 1, j, to_json(u))\n"), 0, "r"),
        serde_json::json!(7)
    );
    assert_eq!(
        value(&with("r := if(s, vi, vi)\n"), 0, "r"),
        serde_json::json!([1, 2, 3])
    );
    assert_eq!(type_of(&with("r := if(b, by, by)\n"), "r"), "bytes");
    assert_eq!(type_of(&with("r := if(b, vs, vs)\n"), "r"), "vec_str");
    refused(&with("r := j < j\n"), "a JSON value has no order");
    refused(
        &with("r := vi == vf\n"),
        "compares a vec_i32 with a vec_f64",
    );
    refused(
        &with("r := if(b, j, by)\n"),
        "its branches are a json and a bytes",
    );
}

/// Converting to `bool` is the truth rule wherever a program converts:
/// `as bool`, a hole declared `bool`, a selection's condition; a NaN is
/// true; and no number reaches a `bool` port without one (L8).
#[test]
fn converting_to_bool_is_the_truth_rule() {
    assert_eq!(value(&with("r := s as bool\n"), 0, "r"), true);
    assert_eq!(value(&with("r := \"false\" as bool\n"), 0, "r"), false);
    assert_eq!(value(&with("r := nan as bool\n"), 0, "r"), true);
    assert_eq!(value(&with("r := f as bool\n"), 0, "r"), true);
    assert_eq!(value(&with("r := truth(nan)\n"), 0, "r"), true);
    assert_eq!(value(&with("r := select(s, 1, 2)\n"), 0, "r"), 1);
    assert_eq!(value(&with("r := select(\"\", 1, 2)\n"), 0, "r"), 2);
    assert_eq!(value(&with("r := select_u64(nan, 1, 2)\n"), 0, "r"), 1);
    assert_eq!(value(&with("r := select_u64(0.0, 1, 2)\n"), 0, "r"), 2);
    assert_eq!(
        value(
            &with("tile t : json := { \"s\": ${s: bool}, \"z\": ${0.0: bool} }\n"),
            0,
            "t"
        ),
        "{ \"s\": true, \"z\": false }"
    );
    refused(
        &with("r := bool_not(cycle)\n"),
        "cannot connect u64 output to bool input",
    );
    refused(
        &with("m(x: u64) -> (o: bool) := { o := x }\nr := m(u)\n"),
        "output 'o' is declared bool but its body answers u64, which does not widen to bool",
    );
}

/// One widening relation holds at a module's output, a typed `shared`
/// cell's starting value, a module's parameter and a port: `u64` to
/// `f64` among them; a pair outside it is refused at each (L9).
#[test]
fn one_widening_relation_holds_at_every_typed_boundary() {
    assert_eq!(
        value(
            &with("m(x: u64) -> (c: f64) := { c := x }\nr := m(u)\n"),
            0,
            "r"
        ),
        7.0
    );
    assert_eq!(value(&with("shared c: u64 := n8\nr := c\n"), 0, "r"), 5);
    assert_eq!(type_of(&with("shared c: u64 := n8\nr := c\n"), "r"), "u64");
    assert_eq!(value(&with("shared c: u64 := 1 > 0\nr := c\n"), 0, "r"), 1);
    assert_eq!(value(&with("shared c: f64 := u\nr := c\n"), 0, "r"), 7.0);
    refused(
        &with("shared d: i64 := 2 - 7\n"),
        "the starting value `(2 - 7)` is a u64, which does not widen to i64",
    );
    refused(
        &with("shared d: u64 := f\n"),
        "the starting value `f` is a f64, which does not widen to u64",
    );
}

/// A module's parameter is a typed slot: a wire reaches it by the
/// widening relation or is refused, a literal is a value of its type,
/// and the body reads it as its declared type (L10).
#[test]
fn a_module_parameter_is_a_typed_slot() {
    let mt = "mt(x: u8) -> (o: str) := { o := type_of(x) }\n";
    refused(
        &with(&format!("{mt}r := mt(cycle)\n")),
        "module `mt`: its u8 parameter `x` takes `cycle`, a u64, which does not widen to u8",
    );
    assert_eq!(value(&with(&format!("{mt}r := mt(5)\n")), 0, "r"), "u8");
    assert_eq!(value(&with(&format!("{mt}r := mt(n8)\n")), 0, "r"), "u8");
    refused(
        &with(&format!("{mt}r := mt(256)\n")),
        "the literal 256 is no value of its u8 parameter `x`: value 256 exceeds u8::MAX (255)",
    );
    let mi = "mi(x: i64) -> (o: i64) := { o := x }\n";
    assert_eq!(value(&with(&format!("{mi}r := mi(2)\n")), 0, "r"), 2);
    assert_eq!(value(&with(&format!("{mi}r := mi(-2)\n")), 0, "r"), -2);
    assert_eq!(type_of(&with(&format!("{mi}r := mi(2)\n")), "r"), "i64");
    let mf = "mf(x: f64) -> (o: str) := { o := type_of(x) }\n";
    assert_eq!(value(&with(&format!("{mf}r := mf(u)\n")), 0, "r"), "f64");
    assert_eq!(value(&with(&format!("{mf}r := mf(2)\n")), 0, "r"), "f64");
    refused(
        &with("mu(x: u64) -> (o: u64) := { o := x }\nr := mu(1.5)\n"),
        "its parameter `x` is u64, and a float literal is not a value of type u64",
    );
}

/// An outer `const` whose value is known when the program is built is
/// known inside a body too: a tile's projection body and a `for` body
/// pass it to a constant parameter, as the program's own bindings do, on
/// every engine, and it reads as its value there.
#[test]
fn an_outer_known_const_is_known_inside_a_body() {
    let tile = "input cycle: u64\n\
                const n := 500 * 2\n\
                tile t : text := \"@for i in 0..3 sep \\\",\\\" {${shuffle(i, size: n)}:${n}}\"\n\
                a := shuffle(0, size: 1000)\n\
                b := shuffle(1, size: 1000)\n\
                c := shuffle(2, size: 1000)\n";
    let want = format!(
        "{}:1000,{}:1000,{}:1000",
        value(tile, 0, "a"),
        value(tile, 0, "b"),
        value(tile, 0, "c")
    );
    assert_eq!(value(tile, 0, "t"), serde_json::Value::String(want));
    let body =
        "input cycle: u64\nconst n := 1000\nfor k in 0..2 {\n    x := shuffle(cycle, size: n)\n}\n";
    for engine in engines() {
        compile(body, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
    }
}

/// A destructuring binding of a library call binds no more targets than
/// the node has outputs, refused by name and listing the outputs, as a
/// module's call is.
#[test]
fn a_call_binds_no_more_targets_than_its_node_has_outputs() {
    refused(
        "input cycle: u64\n(a, b, c) := mixed_radix(cycle, 10, 0)\n",
        "line 2, col 14: `mixed_radix` has 2 outputs (`d0`, `d1`), and 3 targets bind it",
    );
    refused(
        "extern w: vec_f64\n(v, s) := is_stable(w, 0.05, 2)\n",
        "`is_stable` has 1 output (`output`), and 2 targets bind it",
    );
}

/// A formal module reads only what its call passes it: a body that reads
/// a name of the calling scope, through a binding or a tile's hole, is
/// refused by name, and a tile's own projection elements and the
/// coordinates of a producer the body binds are its own.
#[test]
fn a_module_body_reads_only_its_parameters_and_its_own_bindings() {
    refused(
        "input cycle: u64\nm(x: u64) -> (y: u64) := {\n    y := x + cycle\n}\nout := m(5)\n",
        "line 5, col 8: module `m` (line 2) reads `cycle`, which is neither one of its \
         parameters nor a binding of its body; a module reads only what its call passes \
         it: declare `cycle` a parameter and pass it",
    );
    refused(
        "input cycle: u64\nk := 3\nm(x: u64) -> (t: str) := {\n    tile t : text := \"${x}-${k}\"\n}\nout := m(5)\n",
        "module `m` (line 3) reads `k`",
    );
    let own = "input cycle: u64\n\
               m(n: u64) -> (t: str) := {\n\
               \x20   grid := for k in 1..3\n\
               \x20   tile t : text := \"@for grid sep \\\",\\\" {${k}} @for j in 0..2 {${j + n}}\"\n\
               }\n\
               out := m(5)\n";
    assert_eq!(value(own, 0, "out"), "1,2 56");
}

/// `default_or`'s fallback adapts to the value's type, a literal one as
/// a value of that type, for every type (L11).
#[test]
fn default_or_takes_a_literal_of_its_values_type() {
    let cases: [(&str, &str, serde_json::Value); 8] = [
        ("i64", "0", serde_json::json!(0)),
        ("i64", "-1", serde_json::json!(-1)),
        ("u8", "7", serde_json::json!(7)),
        ("u64", "3", serde_json::json!(3)),
        ("f32", "1", serde_json::json!(1.0)),
        ("f64", "-2", serde_json::json!(-2.0)),
        ("bool", "true", serde_json::json!(true)),
        ("str", "\"x\"", serde_json::json!("x")),
    ];
    for (ty, fallback, want) in cases {
        let src = format!("input cycle: u64\nextern y: {ty}\nr := default_or(y, {fallback})\n");
        assert_eq!(value_over_none(&src, 0, "r"), want, "{ty} {fallback}");
        assert_eq!(type_of(&src, "r"), ty, "{ty} {fallback}");
    }
}

/// A list literal of literals is a constant typed list wherever it is
/// written: a binding, an argument, an extern's default and a constant
/// list parameter (L12). One with an element computed per cycle is the
/// list of its elements' kind and family, a wire a binding, an argument
/// and an operand take, and a place that takes only a constant refuses
/// it, naming the element (polydat_grammar.md §2.5).
#[test]
fn a_list_literal_is_a_constant_typed_list() {
    assert_eq!(
        value(&with("r := [1, 2]\n"), 0, "r"),
        serde_json::json!([1, 2])
    );
    assert_eq!(type_of(&with("r := [1, -2]\n"), "r"), "vec_i64");
    assert_eq!(type_of(&with("r := [1, 2.5]\n"), "r"), "vec_f64");
    assert_eq!(type_of(&with("r := [\"a\", \"b\"]\n"), "r"), "vec_str");
    assert_eq!(value(&with("r := vec_len_i32([4, 5, 6])\n"), 0, "r"), 3);
    assert_eq!(value(&with("r := vi == [1, 2, 3]\n"), 0, "r"), true);
    assert_eq!(
        value("extern v: vec_i32 = [1, 2]\nr := v\n", 0, "r"),
        serde_json::json!([1, 2])
    );
    assert_eq!(value(&with("r := assert_one_of(u, [1, 7])\n"), 0, "r"), 7);
    assert_eq!(
        value(
            &with("const w := [1, 7]\nr := assert_one_of(u, w)\n"),
            0,
            "r"
        ),
        7
    );
    assert_eq!(
        value(&with("r := [u, 2]\n"), 0, "r"),
        serde_json::json!([7, 2])
    );
    assert_eq!(type_of(&with("r := [u, 2]\n"), "r"), "vec_u64");
    assert_eq!(type_of(&with("r := [u, 2.5]\n"), "r"), "vec_f64");
    assert_eq!(type_of(&with("r := [i, 2]\n"), "r"), "vec_i64");
    assert_eq!(type_of(&with("r := [u > 2, true]\n"), "r"), "vec_bool");
    assert_eq!(type_of(&with("r := [\"{u}\", \"b\"]\n"), "r"), "vec_str");
    assert_eq!(value(&with("r := vec_len_u64([u, u + 1, 3])\n"), 0, "r"), 3);
    assert_eq!(value(&with("r := [u, 1] == [7, 1]\n"), 0, "r"), true);
    refused(
        &with("r := assert_one_of(u, [u, 7])\n"),
        "its element `u` is not a literal",
    );
    refused(
        "extern w: vec_u64 = [u]\nextern u: u64 = 7\n",
        "its element `u` is not a literal",
    );
    refused(
        &with("r := [u, \"a\"]\n"),
        "holds numbers, strings or bools, one kind",
    );
    refused(
        &with("r := [u, i]\n"),
        "no integer type holds every value of both",
    );
    refused(
        &with("r := [vi, 1]\n"),
        "an element of a list is a number, a string or a bool, and `vi` is a vec_i32",
    );
    refused(
        &with("r := []\n"),
        "an empty list literal has no element to say its type",
    );
    refused(
        &with("r := [1, \"a\"]\n"),
        "holds numbers, strings or bools, one kind",
    );
    refused(
        "extern v: vec_i8 = [1, 300]\nr := v\n",
        "element 300 of the list: value 300 out of i8 range",
    );
}

/// The refusal corpus: a program body, after `input cycle: u64`, of each
/// kind of refusal the compiler gives, among them a type mismatch at a
/// call, inside an expression, at an operator, in a module's body, at a
/// record's member and in an `if`, a misspelled function, a starting
/// value no conversion takes and a nested tile's hole.
const REFUSALS: &[&str] = &[
    "extern d: u8 = 1 + 1\n",
    "extern v: vec_i32 = [cycle]\n",
    "extern j: json = 5\n",
    "shared c: u64 := \"x\" + \"y\"\n",
    "shared c: u8 := 1.5\n",
    "r := hash(-2)\n",
    "r := to_f64(cycle, 2)\n",
    "r := \"7\" == 7\n",
    "r := cycle as u8\n",
    "r := 1.5 as u64\n",
    "r := [cycle, \"a\"]\n",
    "r := if(cycle, 1)\n",
    "m(x: u8) -> (o: u8) := { o := x }\nr := m(cycle)\n",
    "m(x: json) -> (o: json) := { o := x }\nr := m(\"[1]\")\n",
    "m(x: u64) -> (o: bool) := { o := x }\nr := m(cycle)\n",
    "r := unfair_coin(cycle, cycle)\n",
    "r := min()\n",
    "r := bool_not(cycle)\n",
    "r := to_json(cycle) < to_json(cycle)\n",
    "shared d: i64 := 2 - 7\n",
    "r := if(cycle, to_json(cycle), u64_to_bytes(cycle))\n",
    "r := hash(to_json(cycle))\n",
    "r := hash(to_json(cycle)) + 1\n",
    "r := to_json(cycle) * 2\n",
    "r := hash(u64_to_bytes(cycle)) * 3\n",
    "m(x: u64) -> (o: u64) := { o := hash(to_json(x)) + 1 }\nr := m(cycle) + 1\n",
    "r := stability(to_json(cycle)).level\n",
    "r := if(cycle > 1, hash(u64_to_bytes(cycle)), 2)\n",
    "extern s: vec_f64\nr := default_or(vec_mean(s), 0.0) * to_json(cycle)\n",
    "r := f64_to_u64(cycle)\n",
    "extern d: u8 = \"soon\"\n",
    "shared d: u8 := \"soon\"\n",
    "tile t : text := \"@for a in 0..2 {@for b in 0..2 {${b: i64}}}\"\n",
];

/// No refusal shows a Rust form: no `Span {`, no syntax-tree variant, no
/// `Value` variant and no type variant, over the refusal corpus (L13).
#[test]
fn no_refusal_shows_a_rust_form() {
    let variants = [
        "Span {",
        "IntLit(",
        "FloatLit(",
        "StringLit(",
        "BoolLit(",
        "ArrayLit(",
        "Ident(",
        "BinOp(",
        "UnaryNeg(",
        "Call(",
        "Json(",
        "Str(",
        "U64(",
        "I64(",
        "F64(",
        "Bool(",
        "VecI32",
        "VecI64",
        "VecF64",
        "VecStr",
        "__operand_",
        "1 arguments",
    ];
    let types = [
        "U8", "U16", "U32", "U64", "I64", "F64", "Str", "Json", "Bytes", "Bool",
    ];
    for body in REFUSALS {
        let src = format!("input cycle: u64\n{body}");
        let text = refusal(&src);
        for v in variants {
            assert!(!text.contains(v), "`{v}` in: {text}\n{src}");
        }
        for t in types {
            let shown = text
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|word| word == t);
            assert!(!shown, "the variant `{t}` in: {text}\n{src}");
        }
    }
}

/// No refusal names a node, a function or a tile the compiler made up:
/// nothing in the refusal corpus's text holds `__` (`__destruct_3`,
/// `r__anon_0`, `__m_0_o`, the catalog's `__str_to_u8`, a nested tile's
/// `__b0`), nor does the failure of a `const` whose node fails at
/// initialization, which names the outputs the node feeds. A node is
/// named as the program wrote it, `'r' (hash)`, or a part of an
/// expression at its position, `` `to_json(…)` at line 2, col 11 ``.
#[test]
fn no_refusal_shows_an_internal_name() {
    let init = "extern text: str = \"x\"\nconst n := vec_len_i32(str_to_vec_i32(text))\n";
    for body in REFUSALS.iter().chain([&init]) {
        let src = format!("input cycle: u64\n{body}");
        let text = refusal(&src);
        assert!(!text.contains("__"), "an internal name in: {text}\n{src}");
    }
}

/// A type mismatch names both ends as the program wrote them, a nested
/// call and an operator at their positions, and a module body's call at
/// its position in the module's text.
#[test]
fn a_type_mismatch_names_what_the_program_wrote() {
    let cases = [
        (
            "r := hash(to_json(cycle))\n",
            "`to_json(…)` at line 2, col 11  ──(json)──▶  input 0 of 'r' (hash), which expects u64",
        ),
        (
            "r := hash(to_json(cycle)) + 1\n",
            "`to_json(…)` at line 2, col 11  ──(json)──▶  input 0 of `hash(…)` at line 2, col 6, \
             which expects u64",
        ),
        (
            "m(x: u64) -> (o: u64) := { o := hash(to_json(x)) + 1 }\nr := m(cycle) + 1\n",
            "`to_json(…)` at line 2, col 38  ──(json)──▶  input 0 of `hash(…)` at line 2, col 33, \
             which expects u64",
        ),
    ];
    for (body, want) in cases {
        let src = format!("input cycle: u64\n{body}");
        let text = refusal(&src);
        assert!(text.contains(want), "want `{want}` in: {text}\n{src}");
    }
}

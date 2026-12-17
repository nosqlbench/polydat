// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Records on every engine and provenance mode (type_system.md §8): a
//! call of a node or module with several outputs answers a record, which
//! a name binds, `.member` reads, and destructuring takes apart by
//! position; `if` selects records member by member; modules take and
//! answer records; `type` names record types; a host reads a record's
//! members as outputs; identical pure calls of a scope are one node; and
//! a record is refused, naming its members, wherever one value is
//! wanted.

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::dsl::stub::{ExprStub, GraphMatter, ScopedExpr, ScopedExprError};
use polydat::kernel::ReadError;
use polydat::{Engine, JitMode, Kernel, Provenance};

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

/// `names` read after the coordinates are put to `cycle`.
fn read(k: &mut dyn Kernel, cycle: u64, names: &[&str]) -> Vec<Value> {
    k.put_coordinates(&[cycle]);
    names.iter().map(|n| k.pull(n)).collect()
}

fn vec_f64(values: &[f64]) -> Value {
    Value::VecF64(SliceArc::from_vec(values.to_vec()))
}

/// How many nodes calling `function` the kernel's engine runs.
fn nodes_calling(k: &dyn Kernel, function: &str) -> usize {
    k.regions()
        .regions
        .iter()
        .flat_map(|r| r.nodes.iter())
        .filter(|n| n.function == function)
        .count()
}

const WINDOW: &str = "extern xs: vec_f64 = \"[1.0, 1.1, 0.9, 1.0]\"\n";

/// A name bound to a call of a node with several outputs is a record:
/// one output per member, under its dotted name, and none under the name
/// itself, which before 0.15.0 read the node's first output.
#[test]
fn a_name_binds_a_record() {
    let src = format!(
        "input cycle: u64\n{WINDOW}p := stability(xs, 0.1, 2)\n(level, stable) := stability(xs, 0.1, 2)\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        let names = k.output_names();
        assert!(
            names.iter().any(|n| n == "p.level") && names.iter().any(|n| n == "p.stable"),
            "{engine}: {names:?}"
        );
        assert!(!names.iter().any(|n| n == "p"), "{engine}: {names:?}");
        let got = read(k.as_mut(), 0, &["p.level", "p.stable", "level", "stable"]);
        assert_eq!(got[0], Value::F64(1.0), "{engine}");
        assert_eq!(got[1], Value::Bool(true), "{engine}");
        assert_eq!((&got[0], &got[1]), (&got[2], &got[3]), "{engine}");
    }
}

/// `.member` reads a member of a call, of a record binding, of a member
/// that is a record, and of a parenthesized record expression; and
/// destructuring takes apart a call and a binding by position.
#[test]
fn members_are_read_of_every_record_expression() {
    let src = "input cycle: u64
type Pair := {d: {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}, tag: u64}
pair(d: {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}, tag: u64) -> (d: {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}, tag: u64) := {
    d := d
    tag := tag
}
t := cycle * 3600000
p := date_components(t)
q := pair(p, 7)
of_call := date_components(t).hour
of_binding := p.hour
nested := q.d.hour
nested_call := pair(p, 9).d.day
of_parens := (date_components(t)).hour + 0
(year, month) := date_components(t)
(d, tag) := q
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        let got = read(
            k.as_mut(),
            5,
            &[
                "of_call",
                "of_binding",
                "nested",
                "nested_call",
                "of_parens",
                "year",
                "month",
                "d.hour",
                "tag",
                "q.d.hour",
                "q.tag",
            ],
        );
        let five = Value::U64(5);
        assert_eq!(
            got,
            vec![
                five.clone(),
                five.clone(),
                five.clone(),
                Value::U64(1),
                five.clone(),
                Value::U64(1970),
                Value::U64(1),
                five.clone(),
                Value::U64(7),
                five,
                Value::U64(7),
            ],
            "{engine}"
        );
    }
}

/// `if` over two records of one type selects member by member, the
/// condition read once.
#[test]
fn if_selects_records_member_by_member() {
    let src = "input cycle: u64
a := date_components(86400000 * 40)
b := date_components(0)
q := if(cycle > 0, a, b)
(qy, qm, qd) := if cycle > 0 { a } else { b }
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        let at0 = read(k.as_mut(), 0, &["q.month", "q.day", "qm", "qd"]);
        assert_eq!(
            at0,
            vec![Value::U64(1), Value::U64(1), Value::U64(1), Value::U64(1)],
            "{engine}"
        );
        let at1 = read(k.as_mut(), 1, &["q.month", "q.day", "qm", "qd"]);
        assert_eq!(
            at1,
            vec![Value::U64(2), Value::U64(10), Value::U64(2), Value::U64(10)],
            "{engine}"
        );
    }
}

/// A module takes a record parameter of its type, reads its members, and
/// answers a record output, by alias or written out.
#[test]
fn modules_take_and_answer_records() {
    let src = "input cycle: u64
type Welford := {n: u64, mean: f64, m2: f64}
start(seed: f64) -> (w: Welford) := {
    w := triple(0, seed, seed)
}
triple(n: u64, mean: f64, m2: f64) -> (n: u64, mean: f64, m2: f64) := {
    n := n
    mean := mean
    m2 := m2
}
step(w: Welford, x: f64) -> (w: {n: u64, mean: f64, m2: f64}) := {
    n := w.n + 1
    d := x - w.mean
    mean := w.mean + d / (n as f64)
    w := triple(n, mean, w.m2 + d * (x - mean))
}
s := step(step(start(0.0), 2.0), 4.0)
variance := s.m2 / ((s.n - 1) as f64)
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        let got = read(k.as_mut(), 0, &["s.n", "s.mean", "s.m2", "variance"]);
        assert_eq!(
            got,
            vec![
                Value::U64(2),
                Value::F64(3.0),
                Value::F64(2.0),
                Value::F64(2.0)
            ],
            "{engine}"
        );
    }
}

/// A `type` alias names a structural record type: written out, the same
/// members are the same type. A library file exports the aliases it
/// declares.
#[test]
fn type_aliases_are_structural_and_exported_by_library_files() {
    let src = "input cycle: u64
type A := {x: u64, y: u64}
type B := {x: u64, y: u64}
both(x: u64, y: u64) -> (x: u64, y: u64) := {
    x := x
    y := y
}
swap(p: A) -> (o: B) := {
    o := both(p.y, p.x)
}
r := swap(swap(both(cycle, 2)))
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(
            read(k.as_mut(), 3, &["r.x", "r.y"]),
            vec![Value::U64(3), Value::U64(2)],
            "{engine}"
        );
    }
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("records_library_types");
    std::fs::create_dir_all(&dir).expect("library dir");
    std::fs::write(
        dir.join("points.polydat"),
        "type Point := {x: u64, y: u64}\n",
    )
    .expect("library file");
    let src = "input cycle: u64
both(x: u64, y: u64) -> (x: u64, y: u64) := {
    x := x
    y := y
}
flip(p: Point) -> (q: Point) := {
    q := both(p.y, p.x)
}
f := flip(both(cycle, 9))
";
    let mut k = compile(src, &CompileOptions::default().lib_paths([&dir])).expect("compile");
    assert_eq!(
        read(k.as_mut(), 4, &["f.x", "f.y"]),
        vec![Value::U64(9), Value::U64(4)]
    );
}

/// A `shared` record is one cell per member, each starting at its
/// member of the starting value.
#[test]
fn a_shared_record_is_a_cell_per_member() {
    let src = format!(
        "input cycle: u64\n{WINDOW}shared w: {{level: f64, stable: bool}} := stability(xs, 0.1, 2)\nup := w.level + 1.0\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        assert_eq!(
            read(k.as_mut(), 0, &["w.level", "w.stable", "up"]),
            vec![Value::F64(1.0), Value::Bool(true), Value::F64(2.0)],
            "{engine}"
        );
    }
}

/// A shared record's starting value that reads a coordinate is refused
/// naming the member as the program writes it, `w.level`, never the
/// cell the compiler holds it in (`w__level`): what the statement
/// superfuzzer's covering tier found in a mutant whose list extern's
/// name had been damaged into a name read as a coordinate.
#[test]
fn a_shared_records_start_over_a_coordinate_names_the_member_as_written() {
    let err = refusal(
        "input cycle: u64\nshared w: {level: f64, stable: bool} := stability(xsx, 0.1, 2)\n\
         up := w.level + 1.0\n",
    );
    assert!(
        err.contains("the starting value of shared 'w.level' reads the coordinate 'xsx'"),
        "{err}"
    );
    assert!(!err.contains("__"), "{err}");
}

/// A comprehension source that names nothing, near a record's member,
/// is refused with the member suggested as the program writes it,
/// `px.hour`, never as the wire it is held in (`px__hour`): what the
/// statement superfuzzer's deep tier found in a mutant.
#[test]
fn a_name_near_a_records_member_suggests_the_member_as_written() {
    let err = refusal(
        "input cycle: u64\npx := date_components(cycle)\n\
         q := sum_of(for k in pxhour, map: to_f64(_))\n",
    );
    assert!(err.contains("V3"), "{err}");
    assert!(!err.contains("__"), "{err}");
}

/// Every refusal of a record, with its exact text.
#[test]
fn records_are_refused_where_one_value_is_wanted() {
    let head = format!("input cycle: u64\n{WINDOW}p := stability(xs, 0.1, 2)\n");
    let cases: &[(&str, &str)] = &[
        (
            "a := stability(xs).nope",
            "`stability(xs).nope` at line 4, col 19: `stability(xs)` has members `level`, `stable`, and no member `nope`",
        ),
        (
            "b := p.nope",
            "`p.nope` at line 4, col 6: `p` has members `level`, `stable`, and no member `nope`",
        ),
        (
            "k := cycle.m",
            "`cycle.m` at line 4, col 6: `cycle` is a u64, not a record, so it has no member `m`",
        ),
        (
            "l := p.level.x",
            "`p.level.x` at line 4, col 6: `p.level` is a f64, not a record, so it has no member `x`",
        ),
        (
            "q := (cycle + 1).m",
            "`(cycle + 1).m` at line 4, col 17: `(cycle + 1)` is a u64, not a record, so it has no member `m`",
        ),
        (
            "c := p + 1",
            "line 4, col 6: `p` is a record with members `level`, `stable`, and an operand of `+` is one value; read one of its members, such as `p.level`",
        ),
        (
            "d := p == p",
            "line 4, col 6: `p` is a record with members `level`, `stable`, and records are not compared with `==`; read one of its members, such as `p.level`",
        ),
        (
            "e := !p",
            "line 4, col 7: `p` is a record with members `level`, `stable`, and `!` negates a truth, and a record has none; read one of its members, such as `p.level`",
        ),
        (
            "m := -p",
            "line 4, col 7: `p` is a record with members `level`, `stable`, and the operand of `-` is one value; read one of its members, such as `p.level`",
        ),
        (
            "h := p && true",
            "line 4, col 6: `p` is a record with members `level`, `stable`, and `&&` reads a truth, and a record has none; read one of its members, such as `p.level`",
        ),
        (
            "f := if(p, 1, 2)",
            "line 4, col 9: `p` is a record with members `level`, `stable`, and the condition of `if` is a truth, and a record has none; read one of its members, such as `p.level`",
        ),
        (
            "g := hash(p)",
            "line 4, col 11: `p` is a record with members `level`, `stable`, and the parameter `input` of `hash` takes one value; read one of its members, such as `p.level`",
        ),
        (
            "n := p as f64",
            "line 4, col 6: `p` is a record with members `level`, `stable`, and `as f64` converts one value; read one of its members, such as `p.level`",
        ),
        (
            "z := date_components(cycle) + 1",
            "line 4, col 6: `date_components(cycle)` is a record with members `year`, `month`, `day`, `hour`, `minute`, `second`, `millis`, and an operand of `+` is one value; read one of its members, such as `date_components(cycle).year`",
        ),
        (
            "o := if(cycle > 0, p, 3)",
            "line 4, col 6: `if((cycle > 0), p, 3)`: its branches are a record {level: f64, stable: bool} and a u64; an `if` over records takes two records of one type",
        ),
        (
            "(x1, x2, x3) := p",
            "line 4, col 17: `p` has 2 members (`level`, `stable`), and 3 targets bind it",
        ),
        (
            "(x1, x2, x3) := stability(xs)",
            "line 4, col 17: `stability` has 2 outputs (`level`, `stable`), and 3 targets bind it",
        ),
        (
            "s(w: {a: u64}) -> (o: u64) := {\n o := w.a\n}\nt := s(p)",
            "line 7, col 8: module `s`: its parameter `w` is a record {a: u64}, and `p` is a record {level: f64, stable: bool}; a record parameter takes a record of its type",
        ),
        (
            "s(w: {level: f64, stable: bool}) -> (o: f64) := {\n o := w.level\n}\nt := s(cycle)",
            "line 7, col 8: module `s`: its parameter `w` is a record {level: f64, stable: bool}, and `cycle` is a u64; a record parameter takes a record of its type",
        ),
        (
            "s(v: f64) -> (o: f64) := {\n o := v\n}\nt := s(p)",
            "line 7, col 8: `p` is a record with members `level`, `stable`, and the parameter `v` of `s` takes one value; read one of its members, such as `p.level`",
        ),
        (
            "s(v: f64) -> (o: {level: u64}) := {\n o := v\n}\nt := s(1.0)",
            "module 's' (line 4): output 'o' is declared a record {level: u64}, and its body binds no record `o`",
        ),
        (
            "type T := {a: u64}\ntype T := {b: u64}",
            "`type T` at line 5, col 1: `T` is declared at line 4 as well; a type is declared once in a scope",
        ),
        (
            "u(a: u64) -> (o: Nope) := {\n o := a\n}",
            "module 'u' (line 4): `Nope` is not a type: neither a type keyword nor a `type` declared in this scope or exported by a library module",
        ),
        (
            "type L := {next: L}\nu(a: L) -> (o: u64) := {\n o := 1\n}",
            "the type names itself through its members, so it has no end",
        ),
        (
            "shared w: {n: u64} := p",
            "shared binding 'w: {n: u64}': the starting value `p` is a record {level: f64, stable: bool}, and a cell of a record {n: u64} starts from a value of its type",
        ),
    ];
    for (line, expected) in cases {
        let src = format!("{head}{line}\n");
        let got = refusal(&src);
        assert!(
            got.contains(expected),
            "{line}\n  got: {got}\n want: {expected}"
        );
    }
}

/// A host reads a record's members as outputs: listed under their dotted
/// names, each resolved by `output`, and all of them by `output_record`,
/// in order, a nested record's under its path.
#[test]
fn a_host_reads_a_records_members() {
    let src = "input cycle: u64
pair(a: u64, b: u64) -> (a: u64, b: u64) := {
    a := a
    b := b
}
wrap(p: {a: u64, b: u64}, t: u64) -> (p: {a: u64, b: u64}, t: u64) := {
    p := p
    t := t
}
r := wrap(pair(cycle, cycle + 1), 9)
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        let names = k.output_names();
        for member in ["r.p.a", "r.p.b", "r.t"] {
            assert!(names.iter().any(|n| n == member), "{engine}: {names:?}");
        }
        let members = k.output_record("r").expect("a record");
        let paths: Vec<&str> = members.iter().map(|m| m.path()).collect();
        assert_eq!(paths, ["p.a", "p.b", "t"], "{engine}");
        for m in &members {
            let by_name = k.output(&format!("r.{}", m.path())).expect("member");
            assert_eq!(by_name, m.output(), "{engine}");
        }
        let inner = k.output_record("r.p").expect("a nested record");
        assert_eq!(
            inner.iter().map(|m| m.path()).collect::<Vec<_>>(),
            ["a", "b"],
            "{engine}"
        );
        assert!(k.output_record("cycle").is_none(), "{engine}");
        assert!(k.output_record("r.t").is_none(), "{engine}");
        assert_eq!(
            read(k.as_mut(), 4, &["r.p.a", "r.p.b", "r.t"]),
            vec![Value::U64(4), Value::U64(5), Value::U64(9)],
            "{engine}"
        );
    }
}

/// The scoped expression of issue #1, written with the predicate rule
/// in force: a predicate over `is_stable` and a member of `stability`,
/// whose truth follows the window; a record bound as a scoped
/// expression is read by member and refused as one value.
#[test]
fn a_scoped_expression_reads_a_member_and_binds_a_record() {
    for engine in engines() {
        let parent = kernel("input cycle: u64\nbase := 40\n", engine);
        let mut matter = GraphMatter::new();
        matter
            .extern_wire_typed("xs", polydat::ast::PortType::VecF64)
            .bind(
                ExprStub::parse(
                    "__pred",
                    "is_stable(xs, 0.1, 8) && stability(xs, 0.1, 8).level < 5.0e7",
                )
                .expect("parse"),
            );
        let mut pred = ScopedExpr::bind(parent.as_ref(), "__pred", matter).expect("bind");
        let steady = vec_f64(&[100.0; 8]);
        let noisy = vec_f64(&[1.0, 100.0, 1.0, 100.0, 1.0, 100.0, 1.0, 100.0]);
        let high = vec_f64(&[6.0e7; 8]);
        assert!(
            pred.set("xs", steady).unwrap().is_true().unwrap(),
            "{engine}"
        );
        assert!(
            !pred.set("xs", noisy).unwrap().is_true().unwrap(),
            "{engine}"
        );
        assert!(
            !pred.set("xs", high).unwrap().is_true().unwrap(),
            "{engine}"
        );

        let mut matter = GraphMatter::new();
        matter
            .extern_wire_typed("xs", polydat::ast::PortType::VecF64)
            .bind(ExprStub::parse("__r", "stability(xs, 0.1, 2)").expect("parse"));
        let mut record = ScopedExpr::bind(parent.as_ref(), "__r", matter).expect("bind");
        record.set("xs", vec_f64(&[2.0, 2.0])).unwrap();
        assert_eq!(record.member("level").unwrap(), Value::F64(2.0), "{engine}");
        assert_eq!(
            record.member("stable").unwrap(),
            Value::Bool(true),
            "{engine}"
        );
        let refused = record.pull().unwrap_err();
        assert_eq!(
            refused,
            ScopedExprError::Record {
                output: "__r".into(),
                members: vec!["level".into(), "stable".into()],
            },
            "{engine}"
        );
        assert_eq!(
            refused.to_string(),
            "scoped-expr output: `__r` is a record with members `level`, `stable`, which is no one value: read one of its members with `member`"
        );
        assert!(record.is_true().is_err(), "{engine}");
        assert!(
            matches!(
                record.member("nope"),
                Err(ScopedExprError::Output(ReadError::UnknownOutput { .. }))
            ),
            "{engine}"
        );
    }
    let refused = refusal(&format!(
        "input cycle: u64\n{WINDOW}a := stability(xs).nope\n"
    ));
    assert!(refused.contains("`level`, `stable`"), "{refused}");
}

/// Identical calls of a pure node in a scope are one node, so
/// `f(xs).a + f(xs).b` evaluates `f` once per generation on every
/// engine, and its members agree; a nondeterministic node, a call in a
/// `const` or `volatile` binding, and calls whose arguments differ are
/// their own.
#[test]
fn identical_pure_calls_are_one_node() {
    let src = format!(
        "input cycle: u64\n{WINDOW}a := stability(xs, 0.1, 2).level + if(stability(xs, 0.1, 2).stable, 1.0, 0.0)\n\
         b := stability(xs, 0.1, 2).level\nc := stability(xs, 0.1).level\nd := stability(xs, margin: 0.1).level\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        // The default `min_samples` filled, `stability(xs, 0.1)` and
        // `stability(xs, margin: 0.1)` are one call with each other, and
        // `stability(xs, 0.1, 2)` another.
        assert_eq!(nodes_calling(k.as_ref(), "stability"), 2, "{engine}");
        assert_eq!(
            read(k.as_mut(), 0, &["a", "b"]),
            vec![Value::F64(2.0), Value::F64(1.0)],
            "{engine}"
        );
    }
    let distinct = "input cycle: u64
a := counter()
b := counter()
h1 := hash(cycle)
volatile h2 := hash(cycle)
s1 := hash(cycle) + 1
s2 := hash(cycle) + 2
";
    for engine in engines() {
        let mut k = kernel(distinct, engine);
        assert_eq!(nodes_calling(k.as_ref(), "counter"), 2, "{engine}");
        // `h1`, `s1` and `s2` share one `hash(cycle)`; the `volatile`
        // `h2` is its own.
        assert_eq!(nodes_calling(k.as_ref(), "hash"), 2, "{engine}");
        let plain = kernel(&distinct.replace("volatile ", ""), engine);
        assert_eq!(nodes_calling(plain.as_ref(), "hash"), 1, "{engine}");
        let got = read(k.as_mut(), 0, &["a", "b", "h1", "h2"]);
        assert_eq!(got[..2], [Value::U64(0), Value::U64(0)], "{engine}");
        assert_eq!(got[2], got[3], "{engine}");
    }
    // A `const` is fixed when the scope starts; the same call per cycle
    // is not shared with it, and follows its input.
    let fixed = "input cycle: u64\nextern e: u64 = 1\nconst k := hash(e)\nj := hash(e)\n";
    for engine in engines() {
        let mut k = kernel(fixed, engine);
        let before = read(k.as_mut(), 0, &["k", "j"]);
        assert_eq!(before[0], before[1], "{engine}");
        k.set_input("e", Value::U64(2)).unwrap();
        let after = read(k.as_mut(), 1, &["k", "j"]);
        assert_eq!(after[0], before[0], "{engine}: the const is fixed");
        assert_ne!(
            after[1], before[1],
            "{engine}: the per-cycle call follows `e`"
        );
    }
}

/// A traversal body reads a member of a record of the scope around it,
/// which reaches the body under its dotted name, and binds records of
/// its own.
#[test]
fn a_body_reads_an_outer_records_member() {
    let src = "input cycle: u64
p := date_components(cycle * 86400000)
for k in 1..3 {
    h := p.day + k
    q := date_components(k * 86400000)
    d := q.day
}
";
    for engine in engines() {
        let mut root = kernel(src, engine);
        root.put_coordinates(&[0]);
        let stream = root.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut got = Vec::new();
        for index in 0..stream.len() {
            let mut act = stream
                .activation_on(index, engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            act.for_each_cycle(|_, k| {
                got.push((k.pull("h"), k.pull("d"), k.pull("q.day")));
            });
        }
        assert_eq!(
            got,
            vec![
                (Value::U64(2), Value::U64(2), Value::U64(2)),
                (Value::U64(3), Value::U64(3), Value::U64(3)),
            ],
            "{engine}"
        );
    }
}

/// A module's refusals inside an inlined body are written in the
/// program's names: a record parameter given one value names the
/// argument by its position, an argument that does not compile is
/// refused for its own reason, and an output the body never binds is
/// named as written. Before the fix each named the inlining's wires
/// (`__obs_0_s__span.lo`, `__span_0_lo`), and the first called an
/// unknown function's call a `u64`.
#[test]
fn a_modules_refusals_inside_its_body_are_in_the_programs_names() {
    let head = "input cycle: u64
type Span := {lo: f64, hi: f64}
stats(span: Span, n: u64) -> (span: Span, n: u64) := {
    span := span
    n := n
}
span(lo: f64, hi: f64) -> (lo: f64, hi: f64) := {
    lo := lo
    hi := hi
}
";
    let cases = [
        (
            "obs(s: {span: Span, n: u64}, x: f64) -> (s: {span: Span, n: u64}) := {\n    \
             s := stats(min(s.span.lo, x), s.n + 1)\n}\ny := obs(stats(span(1.0, 2.0), 0), 3.0)",
            "line 12, col 16: module `stats`: its parameter `span` is a record {lo: f64, hi: \
             f64}, and the argument is a f64; a record parameter takes a record of its type",
        ),
        (
            "obs(s: {span: Span, n: u64}, x: f64) -> (s: {span: Span, n: u64}) := {\n    \
             s := stats(nospan(s.span.lo, x), s.n + 1)\n}\ny := obs(stats(span(1.0, 2.0), 0), 3.0)",
            "unknown function: 'nospan'",
        ),
        (
            "half(lo: f64, hi: f64) -> (lo: f64, hi: f64) := {\n    lo_ := lo\n    hi := hi\n}\n\
             y := half(1.0, 2.0)",
            "module 'half' (line 11): output 'lo' is declared, and its body binds no `lo`; bind \
             it in the body (`lo := …`)",
        ),
    ];
    for (body, want) in cases {
        let src = format!("{head}{body}\n");
        let got = refusal(&src);
        assert!(got.starts_with(want), "{src}\n  got: {got}\n want: {want}");
        assert!(!got.contains("__"), "{got}");
    }
}

/// A type mismatch whose wire is a record's member shows the wire as the
/// program wrote it, `p_pr.min`, on every engine, never the name the
/// member is held under (`p_pr__min`): what the statement superfuzzer's
/// covering tier found in a mutant that made `vec_sum` a `sum`.
#[test]
fn a_type_mismatch_shows_a_member_wire_as_written() {
    let src = "input cycle: u64\nextern p_xs: vec_f64 = \"[1.0, 1.1, 0.9, 1.0]\"\n\
               p_pr := stability_profile(p_xs, [2, 4], buckets: 2, reducer: vec_max_f64, \
               min_samples: 2)\np_lo := vec_>sum(p_pr.min) + 1.0\n";
    let want = "type mismatch: cannot connect vec_f64 output to u64 input\n\n  'p_pr.min' \
                (identity)  ──(vec_f64)──▶  input 0 of `sum(p_pr.min)` at line 4, col 14, which \
                expects u64\n\n";
    for engine in engines() {
        match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}"),
        }
    }
}

/// A member read of a call of an unknown function is refused as the
/// unknown function, with the name it may be meant for, however deep
/// the read. Before the fix it was refused as a member of a u64
/// (`` `nosuc(cycle)` is a u64, not a record ``).
#[test]
fn a_member_of_an_unknown_call_is_refused_as_the_unknown_function() {
    let tail = "\n\n  This function is not registered in the wiring function library.\n  \
                See the registered wiring functions for the available names.";
    let cases = [
        (
            "a := nosuc(cycle).mean",
            format!("unknown function: 'nosuc'\n\n  Did you mean 'cos'?{tail}"),
        ),
        (
            "a := nosuch(cycle).mean.x",
            format!("unknown function: 'nosuch'\n{tail}"),
        ),
    ];
    for (line, want) in cases {
        let src = format!("input cycle: u64\n{line}\n");
        for engine in engines() {
            match compile(&src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: built\n{src}"),
                Err(e) => assert_eq!(e.to_string(), want, "{engine}: {src}"),
            }
        }
    }
}

/// A host reads the members of the records the program names, and of no
/// record the compiler names for a value nested in an expression: an
/// `if` over records destructured on the spot, and a fold's start.
/// Before the fix each was listed as a record of its own
/// (`qy__anon_3.month`, `k__anon_2.sum`).
#[test]
fn a_record_the_compiler_names_is_no_hosts_record() {
    let src = "input cycle: u64
a := date_components(86400000 * 40)
b := date_components(0)
(qy, qm, qd) := if cycle > 0 { a } else { b }
k := fold(for i in 0..3, kahan_step, kahan(0.0, 0.0), map: to_f64(_))
";
    for engine in engines() {
        let mut k = kernel(src, engine);
        let made_up: Vec<String> = k
            .output_names()
            .into_iter()
            .filter(|n| n.split_once('.').is_some_and(|(r, _)| r.contains("__")))
            .collect();
        assert!(made_up.is_empty(), "{engine}: {made_up:?}");
        assert_eq!(
            read(k.as_mut(), 1, &["qm", "qd", "k.sum"]),
            vec![Value::U64(2), Value::U64(10), Value::F64(3.0)],
            "{engine}"
        );
    }
}

/// A record read whole where one value is wanted is refused naming its
/// members in a tile's hole and branch condition, and in a `for` body or
/// a tile projection body, which receive an outer record by its members
/// only, and a member read there that names no member is refused as
/// the scope refuses it. Before the fix a hole named the internal wire
/// (`unknown wire: '__tile_t_h0'`), a body called the record an unknown
/// wire, and its unknown member a projection of no cursor. A position in
/// a hole is the tile's (`line 3, col 1`), where it was a line of the
/// hole's text (`line 1, col 1`).
#[test]
fn a_record_read_whole_by_a_tile_or_a_body_is_refused_by_name() {
    let head = "input cycle: u64\nrec := date_components(cycle)\n";
    let members = "`year`, `month`, `day`, `hour`, `minute`, `second`, `millis`";
    let cases = [
        (
            "tile t : text := \"${rec}\"",
            format!(
                "tile 't': hole `rec`: line 3, col 1: `rec` is a record with members {members}, \
                 and a tile's hole writes one value; read one of its members, such as `rec.year`"
            ),
        ),
        (
            "tile t : text := \"@if rec { x }\"",
            format!(
                "tile 't': hole `if rec`: line 3, col 1: `rec` is a record with members {members}, \
                 and the condition of `if` is a truth, and a record has none; read one of its \
                 members, such as `rec.year`"
            ),
        ),
        (
            "tile t : text := \"@for k in 1..3 { ${rec} }\"",
            format!(
                "tile 't': projection body: hole `rec`: `rec` is a record of the scope around the \
                 body, with members {members}, and a body receives such a record by its members; \
                 read one of its members, such as `rec.year`"
            ),
        ),
        (
            "tile t : text := \"@for k in 1..3 { ${date_components(k)} }\"",
            format!(
                "tile 't': projection body: hole `date_components(k)`: line 3, col 1: \
                 `date_components(k)` is a record with members {members}, and a tile's hole writes \
                 one value; read one of its members, such as `date_components(k).year`"
            ),
        ),
        (
            "tile t : text := \"@for k in 1..3 { ${rec.nope} }\"",
            format!(
                "tile 't': projection body: hole `rec.nope`: `rec.nope` at line 3, col 1: `rec` \
                 has members {members}, and no member `nope`"
            ),
        ),
        (
            "for k in 1..3 {\n    y := rec.nope + k\n}",
            format!(
                "`for k in 1..3` at line 3, col 1: `rec.nope` at line 4, col 10: `rec` has \
                 members {members}, and no member `nope`"
            ),
        ),
        (
            "for k in 1..3 {\n    y := rec.day.x + k\n}",
            "`for k in 1..3` at line 3, col 1: `rec.day.x` at line 4, col 10: `rec.day` is a \
             u64, not a record, so it has no member `x`"
                .to_string(),
        ),
        (
            "for k in 1..3 {\n    y := rec + k\n}",
            format!(
                "`for k in 1..3` at line 3, col 1: `rec` is a record of the scope around the body, \
                 with members {members}, and a body receives such a record by its members; read \
                 one of its members, such as `rec.year`"
            ),
        ),
    ];
    for (line, want) in cases {
        let src = format!("{head}{line}\n");
        for engine in engines() {
            let got = match compile(&src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: expected a refusal of:\n{src}"),
                Err(e) => e.to_string(),
            };
            assert_eq!(got, want, "{engine}:\n{src}");
        }
    }
    // A member is read in each of those places.
    let src = format!(
        "{head}tile t : text := \"${{rec.year}} @for k in 1..3 {{ ${{rec.month}} }}\"\n\
         for k in 1..3 {{\n    y := rec.day + k\n}}\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        assert_eq!(
            read(k.as_mut(), 0, &["t"]),
            [Value::Str("1970 11".into())],
            "{engine}"
        );
    }
}

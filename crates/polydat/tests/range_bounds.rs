// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A range's bound or step written as a bare name reads the wire it
//! names, as the same name written as a placeholder does
//! (comprehension_forms.md §3.1.4, §3.1.5; for_traversal.md §3.3): `0..b`
//! is `0..{b}`, in an expression too (`0..(b + 1)`), in every position a
//! comprehension is written, a `fold`'s source, a producer, a `for`
//! statement and its body, a tile's `@for`, a module body's fold,
//! producer and tile, and a module's `for` argument, on every engine and
//! provenance mode.
//!
//! And a predicate's bare word is a name nothing supplies (§5 V3): under
//! `pragma strict` a `for` statement, a producer and a `fold`'s source
//! refuse it, naming it, and outside it each compiles with the V3
//! warning; a tile's `@for`, whose predicate sees only its elements,
//! refuses it in both.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::CompileLedger;
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The interpreter with each cone mode, and each engine in every
/// provenance mode it has, where the build has it.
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

/// The cycles each program is read at.
const CYCLES: [u64; 4] = [0, 1, 2, 5];

/// The programs' shared head: `b` and `c` are wires that change with the
/// cycle, `s` a step, and `add` the step function every fold takes.
const HEAD: &str = "input cycle: u64\n\
                    b := cycle + 1\n\
                    c := cycle + 4\n\
                    s := 2\n\
                    add(acc: u64, x: u64) -> (o: u64) := { o := acc + x }\n\
                    sq(i: u64) -> (y: f64) := { y := to_f64(i * i) }\n";

/// The sum of a range's values at `b`, `c` and `s`.
type Sum = fn(u64, u64, u64) -> u64;

/// Each range form, written with bare bounds, and the sum of its values
/// at `b = cycle + 1`, `c = cycle + 4` and `s = 2`.
fn forms() -> Vec<(&'static str, Sum)> {
    vec![
        ("0..b", |b, _, _| (0..b).sum()),
        ("b..c", |b, c, _| (b..c).sum()),
        ("b..=c", |b, c, _| (b..=c).sum()),
        ("0..c step s", |_, c, s| (0..c).step_by(s as usize).sum()),
        ("0..c..s", |_, c, s| (0..c).step_by(s as usize).sum()),
        ("0..(b + 1)", |b, _, _| (0..b + 1).sum()),
        ("1..(2 * b)", |b, _, _| (1..2 * b).sum()),
    ]
}

/// `form` with each whole word `b`, `c` and `s` in it written as `to`
/// writes it, the keyword `step` and every other word as they are.
fn rename(form: &str, to: impl Fn(&str) -> String) -> String {
    let mut out = String::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if matches!(word.as_str(), "b" | "c" | "s") {
            out.push_str(&to(word));
        } else {
            out.push_str(word);
        }
        word.clear();
    };
    for ch in form.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
            out.push(ch);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// `form` with each bare name it reads as a bound written as a
/// placeholder: the same range, by §3.1.5.
fn braced(form: &str) -> String {
    rename(form, |name| format!("{{{name}}}"))
}

/// What `names` read at each of [`CYCLES`].
fn reads(k: &mut dyn Kernel, names: &[&str]) -> Vec<Vec<Value>> {
    CYCLES
        .iter()
        .map(|&cycle| {
            k.put_coordinates(&[cycle]);
            names.iter().map(|n| k.pull(n)).collect()
        })
        .collect()
}

/// The program that reads `form` in every position that computes a
/// value: a top-level fold and the fold over a producer, a fold in a
/// `for` body, a module body's fold, producer and tile, a module's
/// `for` argument, and a tile. A `for` body reads its scope's `b` as a
/// cascade, so the body's fold over `form` reads it there too.
fn positions(form: &str) -> String {
    format!(
        "{HEAD}\
         ranged(v: u64, w: u64, t: u64) -> (o: u64, p: u64, m: f64, r: str) := {{\n\
         \x20   o := fold(for k in {inner}, add, 0)\n\
         \x20   g := for k in {inner}\n\
         \x20   p := fold(g, add, 0)\n\
         \x20   m := mean_of(for k in {inner}, map: sq(i: _))\n\
         \x20   tile r := \"@for k in {inner} sep \\\",\\\" {{${{k}}}}\"\n\
         }}\n\
         top := fold(for k in {form}, add, 0)\n\
         grid := for k in {form}\n\
         ov := fold(grid, add, 0)\n\
         mean := mean_of(for k in {form}, map: sq(i: _))\n\
         tile t := \"@for k in {form} sep \\\",\\\" {{${{k}}}}\"\n\
         (mo, mp, mm, mr) := ranged(b, c, s)\n\
         (eo, ep, em, er) := ranged(b + 0, c + 0, s + 0)\n",
        inner = rename(form, |name| match name {
            "b" => "v".to_string(),
            "c" => "w".to_string(),
            _ => "t".to_string(),
        }),
    )
}

/// What [`positions`] reads.
const NAMES: &[&str] = &[
    "top", "ov", "mean", "t", "mo", "mp", "mm", "mr", "eo", "ep", "em", "er",
];

/// Every value position reads a bare bound's wire: the same values as
/// the placeholder form, which are the range's own, on every engine and
/// provenance mode.
#[test]
fn a_bare_bound_reads_its_wire_in_every_value_position() {
    for (form, sum) in forms() {
        let bare = positions(form);
        let placeheld = positions(&braced(form));
        let mut expected: Option<Vec<Vec<Value>>> = None;
        for engine in engines() {
            let found = reads(kernel(&bare, engine).as_mut(), NAMES);
            let held = reads(kernel(&placeheld, engine).as_mut(), NAMES);
            assert_eq!(found, held, "{engine}: `{form}` against `{}`", braced(form));
            for (row, &cycle) in found.iter().zip(&CYCLES) {
                let want = sum(cycle + 1, cycle + 4, 2);
                for at in [0, 1, 4, 5, 8, 9] {
                    assert_eq!(
                        row[at],
                        Value::U64(want),
                        "{engine}: `{form}` at cycle {cycle}: {}",
                        NAMES[at]
                    );
                }
                assert_eq!(row[3], row[7], "{engine}: `{form}`: the tiles");
                assert_eq!(row[3], row[11], "{engine}: `{form}`: the tiles");
            }
            match &expected {
                Some(first) => assert_eq!(&found, first, "{engine}: `{form}`"),
                None => expected = Some(found),
            }
        }
    }
}

/// A tile's text for `0..b` and `b..=c` at cycle 2: the range's values,
/// read from the wires.
#[test]
fn a_tile_projects_a_bare_bound_range() {
    let src = format!(
        "{HEAD}tile t := \"@for k in 0..b sep \\\",\\\" {{${{k}}}}|@for k in b..=c sep \\\",\\\" {{${{k}}}}\"\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        k.put_coordinates(&[2]);
        assert_eq!(k.pull("t"), Value::Str("0,1,2|3,4,5,6".into()), "{engine}");
    }
}

/// Each `for` statement's activations, the elements bound at each: a
/// statement at the top, in a `for` body over the outer element and a
/// wire of the scope, and over an earlier clause's element, bare and as
/// a placeholder alike.
#[test]
fn a_for_statement_traverses_a_bare_bound_range() {
    let program = |b: &str, k: &str| {
        format!(
            "{HEAD}\
             for k in 0..{b} {{\n    x := k\n}}\n\
             for k in 1..3, j in 0..{k} {{\n    y := j\n}}\n\
             for k in 1..3 {{\n    \
                 for j in {k}..{b} {{\n        z := j\n    }}\n    \
                 w := k\n}}\n\
             for k in 0..({b} + 1) step s {{\n    v := k\n}}\n"
        )
    };
    let walk = |src: &str, engine: Engine| -> Vec<Vec<Vec<(String, u64)>>> {
        let mut kernel = kernel(src, engine);
        kernel.put_coordinates(&[3]);
        let mut all = Vec::new();
        for stream in kernel
            .traverse_all()
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
        {
            let mut stream = stream;
            let mut tuples = Vec::new();
            while let Some(activation) = stream.advance().unwrap() {
                tuples.push(
                    activation
                        .bindings
                        .iter()
                        .map(|(n, v)| (n.clone(), v.as_u64()))
                        .collect(),
                );
            }
            all.push(tuples);
        }
        all
    };
    let tuple = |pairs: &[(&str, u64)]| -> Vec<(String, u64)> {
        pairs.iter().map(|(n, v)| (n.to_string(), *v)).collect()
    };
    for engine in engines() {
        let bare = walk(&program("b", "k"), engine);
        assert_eq!(bare, walk(&program("{b}", "{k}"), engine), "{engine}");
        // `b` is 4 at cycle 3.
        assert_eq!(
            bare[0],
            (0..4).map(|k| tuple(&[("k", k)])).collect::<Vec<_>>(),
            "{engine}"
        );
        assert_eq!(
            bare[1],
            vec![
                tuple(&[("k", 1), ("j", 0)]),
                tuple(&[("k", 2), ("j", 0)]),
                tuple(&[("k", 2), ("j", 1)]),
            ],
            "{engine}"
        );
        assert_eq!(bare[2].len(), 2, "{engine}");
        assert_eq!(
            bare[3],
            [0, 2, 4]
                .iter()
                .map(|&k| tuple(&[("k", k)]))
                .collect::<Vec<_>>(),
            "{engine}"
        );
    }
}

/// A `for` body's comprehensions over its element and over a wire of the
/// scope around it, as bare bounds, read each activation's element and
/// the scope's wire, as `{k}` and `{b}` do: a fold over `0..k` and over
/// `0..b`, a producer over `0..b` and the fold over it, and a tile over
/// `k..b`. The scope's wire reaches the body as a cascade.
#[test]
fn a_for_body_reads_a_bare_bound_from_its_scope() {
    let program = |k: &str, b: &str| {
        format!(
            "{HEAD}\
             for k in 1..4 {{\n    \
                 inner := fold(for j in 0..{k}, add, 0)\n    \
                 outer := fold(for j in 0..{b}, add, 0)\n    \
                 g := for j in 0..{b}\n    \
                 via := fold(g, add, 0)\n    \
                 tile tt := \"@for j in {k}..{b} sep \\\",\\\" {{${{j}}}}\"\n}}\n"
        )
    };
    let names = ["inner", "outer", "via", "tt"];
    for engine in engines() {
        let mut found = Vec::new();
        for src in [program("k", "b"), program("{k}", "{b}")] {
            let mut kernel = kernel(&src, engine);
            kernel.put_coordinates(&[2]);
            let mut rows = Vec::new();
            for stream in kernel.traverse_all().unwrap() {
                let mut stream = stream;
                while let Some(activation) = stream.advance().unwrap() {
                    let mut body = activation.kernel;
                    rows.push(names.iter().map(|n| body.pull(n)).collect::<Vec<_>>());
                }
            }
            found.push(rows);
        }
        assert_eq!(found[0], found[1], "{engine}");
        // `b` is 3 at cycle 2, and `0..k` sums to k(k-1)/2.
        let want: Vec<Vec<Value>> = (1..4u64)
            .map(|k| {
                vec![
                    Value::U64(k * (k - 1) / 2),
                    Value::U64(3),
                    Value::U64(3),
                    Value::Str(
                        (k..3)
                            .map(|j| j.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                            .into(),
                    ),
                ]
            })
            .collect();
        assert_eq!(found[0], want, "{engine}");
    }
}

/// A bare bound naming nothing the scope has reads None, as a placeholder
/// that names nothing does: the V3 warning names it outside `pragma
/// strict`, and under it the statement is refused, naming it.
#[test]
fn a_bare_bound_that_names_nothing_is_a_v3_read() {
    for engine in engines() {
        let src = "input cycle: u64\nfor k in 0..zz {\n    x := k\n}\n";
        let ledger = CompileLedger::new();
        let mut k = compile(
            src,
            &CompileOptions::default()
                .ledger(ledger.clone())
                .engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let warnings = ledger.unresolved_names();
        assert_eq!(
            warnings.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "`for k in 0..zz` at line 2, col 1: V3: `zz` read by clause 'k' in `0..zz` is \
                 bound neither by the comprehension nor by the scope it is evaluated in, so it \
                 reads None, as a name nothing binds does outside `pragma strict`"
                    .to_string()
            ],
            "{engine}"
        );
        k.put_coordinates(&[1]);
        let mut stream = k.traverse(0).unwrap();
        assert!(stream.advance().unwrap().is_none(), "{engine}");
        let Err(err) = compile(
            &format!("pragma strict\n{src}"),
            &CompileOptions::default().engine(engine),
        ) else {
            panic!("{engine}: compiles under pragma strict")
        };
        assert_eq!(
            err.to_string(),
            "`for k in 0..zz` at line 3, col 1: V3: `zz` read by clause 'k' in `0..zz` is bound \
             neither by the comprehension nor by the scope it is evaluated in",
            "{engine}"
        );
    }
}

/// The predicate `{k} > nosuch` in each position the program compiles it:
/// the statement as the refusal and the warning name it, and the source.
fn predicate_positions() -> Vec<(&'static str, String)> {
    let add = "add(acc: u64, x: u64) -> (o: u64) := { o := acc + x }\n";
    vec![
        (
            "`for k in 0..4 where {k} > nosuch` at line 3, col 1",
            "input cycle: u64\nfor k in 0..4 where {k} > nosuch {\n    x := k\n}\n".to_string(),
        ),
        (
            "`p := for k in 0..4 where {k} > nosuch` at line 3, col 1",
            "input cycle: u64\np := for k in 0..4 where {k} > nosuch\n".to_string(),
        ),
        (
            "`fold(for k in 0..4 where {k} > nosuch, …)` at line 4, col 6",
            format!(
                "input cycle: u64\n{add}o := fold(for k in 0..4 where {{k}} > nosuch, add, 0)\n"
            ),
        ),
    ]
}

/// The V3 text of `{k} > nosuch`'s read, without what the lax warning
/// adds.
const NOSUCH: &str = "V3: `nosuch` read by predicate `{k} > nosuch` is bound neither by the \
                      comprehension nor by the scope it is evaluated in";

/// The hint for a bare word in a predicate.
const HINT: &str = "; a bare word in a predicate is a name, which nothing supplies: a string in \
                    a predicate is quoted, as in `\"nosuch\"`, and a scope's name is read as \
                    `{nosuch}`";

/// Under `pragma strict` a predicate's unknown bare word refuses a `for`
/// statement, a producer and a `fold`'s source, naming it.
#[test]
fn pragma_strict_refuses_an_unknown_predicate_name_in_every_position() {
    for engine in engines() {
        for (statement, src) in predicate_positions() {
            let src = format!("pragma strict\n{src}");
            let Err(err) = compile(&src, &CompileOptions::default().engine(engine)) else {
                panic!("{engine}: compiles under pragma strict\n{src}")
            };
            assert_eq!(
                err.to_string(),
                format!("{statement}: {NOSUCH}{HINT}"),
                "{engine}"
            );
        }
    }
}

/// Outside `pragma strict` each position compiles with the V3 warning,
/// naming the word, and the predicate keeps no tuple.
#[test]
fn an_unknown_predicate_name_warns_outside_strict_in_every_position() {
    for engine in engines() {
        for (statement, src) in predicate_positions() {
            // The line moves up one without the pragma.
            let statement = statement
                .replace("line 3", "line 2")
                .replace("line 4", "line 3");
            let ledger = CompileLedger::new();
            let mut k = compile(
                &src,
                &CompileOptions::default()
                    .ledger(ledger.clone())
                    .engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            let warnings: Vec<String> = ledger
                .unresolved_names()
                .iter()
                .map(ToString::to_string)
                .collect();
            let warning = format!(
                "{statement}: {NOSUCH}, so it reads None, as a name nothing binds does outside \
                 `pragma strict`{HINT}"
            );
            // A traversal over the producer is not written, so each
            // position reads the word once.
            assert_eq!(warnings, vec![warning], "{engine}\n{src}");
            k.put_coordinates(&[1]);
            if src.contains("fold") {
                assert_eq!(k.pull("o"), Value::U64(0), "{engine}");
            }
            for i in 0..k.traversals().len() {
                let mut stream = k.traverse(i).unwrap();
                assert!(stream.advance().unwrap().is_none(), "{engine}");
            }
        }
    }
}

/// A tile's `@for` refuses a predicate's bare word under `pragma strict`
/// and outside it, as it refuses a placeholder naming a wire outside the
/// comprehension: its predicate sees only its elements.
#[test]
fn a_tile_refuses_an_unknown_predicate_name() {
    let refusal = "tile 't': projection `for k in 0..4 where {k} > nosuch`: predicate `{k} > \
                   nosuch` reads the bare word `nosuch`, a name nothing supplies; a projection's \
                   predicate sees only its elements, each read as `{k}`, and a string in a \
                   predicate is quoted, as in `\"nosuch\"`";
    for engine in engines() {
        for pragma in ["", "pragma strict\n"] {
            let src = format!(
                "{pragma}input cycle: u64\ntile t := \"@for k in 0..4 where {{k}} > nosuch {{${{k}}}}\"\n"
            );
            let Err(err) = compile(&src, &CompileOptions::default().engine(engine)) else {
                panic!("{engine}: compiles\n{src}")
            };
            assert_eq!(err.to_string(), refusal, "{engine}");
        }
        // An element read bare is a bare word too.
        let src = "input cycle: u64\ntile t := \"@for k in 0..4 where k > 1 {${k}}\"\n";
        let Err(err) = compile(src, &CompileOptions::default().engine(engine)) else {
            panic!("{engine}: compiles\n{src}")
        };
        assert!(
            err.to_string()
                .contains("reads the bare word `k`, a name nothing supplies"),
            "{engine}: {err}"
        );
    }
}

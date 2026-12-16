// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The warnings of the build reach the host (comprehension_forms.md §5.8,
//! polydat_grammar.md §6.2). A clause whose source the build counts and
//! finds empty, written as a literal range or computed from bounds that
//! read no name, warns on every form that names a comprehension, and
//! says why it is empty, a bound that wrapped among the reasons. An
//! integer sum, difference, product or negation the build folds over
//! values it knows and that wraps warns, in a binding, a `const` and a
//! range's bound. Each is on the tree's compile ledger and in the event
//! log, on every engine in every provenance mode, the program's values
//! are what they were, and a strict compile refuses the program instead.
//! A fold that does not wrap, an explicit wrapping node, and arithmetic
//! at run time warn of nothing. The binary prints the warnings on stderr
//! for `check` and `run`, and `explain` lists them under its warnings.

use std::process::Command;

use polydat::ast::Value;
use polydat::dsl::compile::CompileOptions;
use polydat::dsl::events::{CompileEvent, CompileEventLog, EventLevel};
use polydat::kernel::{BuildWarning, CompileLedger, WrapOp, WrapSite};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine in every provenance mode. A mode an engine does not
/// have is refused at the build, and is skipped.
fn every_mode() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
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

/// Whether `message` is an engine's refusal of a provenance mode it does
/// not have, such as native code's of `push` alone.
fn mode_refused(message: &str) -> bool {
    message.contains(") engine refuses this program: ")
}

/// `src` built on `engine` against a ledger of its own, with the
/// warnings the ledger holds as text, or `None` for a mode the engine
/// does not have.
fn build(src: &str, engine: Engine) -> Option<(Box<dyn Kernel>, Vec<String>)> {
    let ledger = CompileLedger::new();
    let options = CompileOptions::default()
        .engine(engine)
        .ledger(ledger.clone());
    match polydat::dsl::compile(src, &options) {
        Ok(kernel) => {
            assert!(
                std::sync::Arc::ptr_eq(kernel.ledger(), &ledger),
                "{engine}: the kernel's ledger is the compile's"
            );
            let warnings = ledger
                .build_warnings()
                .iter()
                .map(|w| w.to_string())
                .collect();
            Some((kernel, warnings))
        }
        Err(e) if mode_refused(&e.to_string()) => None,
        Err(e) => panic!("{engine}: the build refuses\n{src}\n{e}"),
    }
}

/// The refusal of a strict build of `src` on `engine`, or `None` for a
/// mode the engine does not have.
fn strict_failure(src: &str, engine: Engine) -> Option<String> {
    let options = CompileOptions::default().engine(engine).strict(true);
    match polydat::dsl::compile(src, &options) {
        Ok(_) => panic!("{engine}: a strict build accepts\n{src}"),
        Err(e) => {
            let message = e.to_string();
            (!mode_refused(&message)).then_some(message)
        }
    }
}

/// How the source `{S}` reads where a form writes it: as written, or,
/// in a module body, as the module's inlining writes it.
#[derive(Clone, Copy)]
enum Written {
    AsIs,
    InModule,
}

/// Each form that names a comprehension, with the source `{S}` in it,
/// the heads of the statements that report it (the statement's text
/// when it is not the clause's `for`, and its line and column), the head of its clause's
/// wrap, how it writes the source, and the output whose value it reads
/// at coordinate 7 with the value it has, written, when it has one: a
/// fold over nothing is its initial value, and a tile renders its static
/// text and nothing for the empty `@for`.
struct Form {
    name: &'static str,
    program: &'static str,
    heads: &'static [(Option<&'static str>, u32, u32)],
    wrap_at: (u32, u32),
    written: Written,
    value: Option<(&'static str, &'static str)>,
}

fn forms() -> Vec<Form> {
    vec![
        Form {
            name: "a `for` statement",
            program: "input cycle: u64\nfor p in {S} {\n    x := u64_add(cycle, 1)\n}\n",
            heads: &[(None, 2, 1)],
            wrap_at: (2, 1),
            written: Written::AsIs,
            value: None,
        },
        Form {
            name: "a producer",
            program: "input cycle: u64\nps := for p in {S}\nfor q in ps {\n    x := u64_add(cycle, 1)\n}\n",
            heads: &[(None, 2, 7)],
            wrap_at: (2, 7),
            written: Written::AsIs,
            value: None,
        },
        Form {
            name: "a derivation of a producer",
            program: "input cycle: u64\nps := for p in {S}\nfor ps where {p} > 1 {\n    \
                      x := u64_add(cycle, 1)\n}\n",
            heads: &[(None, 2, 7), (Some("for ps where {p} > 1"), 3, 1)],
            wrap_at: (2, 7),
            written: Written::AsIs,
            value: None,
        },
        Form {
            name: "a fold",
            program: "input cycle: u64\ns := fold(for p in {S}, u64_add, cycle)\n",
            heads: &[(None, 2, 11)],
            wrap_at: (2, 11),
            written: Written::AsIs,
            value: Some(("s", "7")),
        },
        Form {
            name: "a tile's `@for`",
            program: "input cycle: u64\ntile t := { @for p in {S} { ${p} } }\n",
            heads: &[(None, 2, 1)],
            wrap_at: (2, 1),
            written: Written::AsIs,
            value: Some(("t", "{  }")),
        },
        Form {
            name: "a nested tile `@for`",
            program: "input cycle: u64\ntile t := { @for k in 1..3 { @for p in {S} { ${p} } } }\n",
            heads: &[(None, 2, 1)],
            wrap_at: (2, 1),
            written: Written::AsIs,
            value: Some(("t", "{  }")),
        },
        Form {
            name: "a module body",
            program: "input cycle: u64\nm(x: u64) -> (y: u64) := {\n    s := fold(for p in {S}, u64_add, x)\n    \
                      y := s\n}\nz := m(cycle)\n",
            heads: &[(None, 3, 15)],
            wrap_at: (3, 15),
            written: Written::InModule,
            value: Some(("z", "7")),
        },
        Form {
            name: "a `for` body",
            program: "input cycle: u64\nfor q in 1..3 {\n    for p in {S} {\n        x := u64_add(cycle, 1)\n    \
                      }\n}\n",
            heads: &[(None, 3, 5)],
            wrap_at: (3, 5),
            written: Written::AsIs,
            value: None,
        },
    ]
}

/// An empty source as written and as a module body's inlining writes
/// it, why it is empty, given the source as shown, and the fold in it
/// that wraps, when one does.
struct Empty {
    written: &'static str,
    in_module: &'static str,
    reason: fn(&str) -> String,
    wraps: bool,
}

fn empty_sources() -> Vec<Empty> {
    vec![
        Empty {
            written: "5..5",
            in_module: "5..5",
            reason: |_| "it starts at 5, which is not below its end 5".into(),
            wraps: false,
        },
        Empty {
            written: "10..0 step 3",
            in_module: "10..0..3",
            reason: |_| {
                "it starts at 10, which is not below its end 0, and its step of 3 walks up, \
                 away from it"
                    .into()
            },
            wraps: false,
        },
        Empty {
            written: "(10 + 0)..5",
            in_module: "((10 + 0))..5",
            reason: |_| "it starts at 10, which is not below its end 5".into(),
            wraps: false,
        },
        Empty {
            written: "(0 - 5)..=(10 + 0) step 5",
            in_module: "((0 - 5))..=((10 + 0)) step 5",
            reason: |shown| {
                let start = shown.split("..").next().unwrap_or_default();
                format!(
                    "it starts at 18446744073709551611, which is past its end 10, and its step \
                     of 5 walks up, away from it, because its start `{start}` wrapped: `0 - 5` \
                     is 18446744073709551611 as u64"
                )
            },
            wraps: true,
        },
    ]
}

/// The warning a statement at `head` gives for the clause `p in shown`.
fn empty_warning(shown: &str, head: (Option<&str>, u32, u32), reason: &str) -> String {
    let statement = match head.0 {
        Some(text) => text.to_string(),
        None => format!("for p in {shown}"),
    };
    format!(
        "`{statement}` at line {}, col {}: `p in {shown}` has no values: {reason}; every \
         composition it takes part in dispenses nothing",
        head.1, head.2
    )
}

/// The wrap of `0 - 5` in the clause `p in shown` at `at`.
fn clause_wrap(shown: &str, at: (u32, u32)) -> String {
    format!(
        "clause `p in {shown}`: `0 - 5` at line {}, col {} wraps to 18446744073709551611 as u64; \
         write `-5` or `to_i64(0) - 5` for a signed value",
        at.0, at.1
    )
}

/// A clause whose source the build counts as empty, literal or computed,
/// warns in every form, on every engine in every mode, once for each
/// statement that names it, saying why; a computed bound that wrapped is
/// named, and is a warning of its own at the statement that writes it.
/// The program builds and its values are the empty source's.
#[test]
fn an_empty_source_warns_in_every_form() {
    for form in forms() {
        for empty in empty_sources() {
            let src = form.program.replace("{S}", empty.written);
            let shown = match form.written {
                Written::AsIs => polydat_shown(empty.written),
                Written::InModule => empty.in_module.to_string(),
            };
            let reason = (empty.reason)(&shown);
            let mut expected = Vec::new();
            for (i, head) in form.heads.iter().enumerate() {
                expected.push(empty_warning(&shown, *head, &reason));
                if empty.wraps && i == 0 {
                    expected.push(clause_wrap(&shown, form.wrap_at));
                }
            }
            for engine in every_mode() {
                let Some((mut kernel, warnings)) = build(&src, engine) else {
                    continue;
                };
                assert_eq!(warnings, expected, "{} on {engine}:\n{src}", form.name);
                if let Some((output, value)) = form.value {
                    kernel.put_coordinates(&[7]);
                    let got = kernel.pull(output).to_display_string();
                    assert_eq!(got, value, "{} on {engine}", form.name);
                }
            }
        }
    }
}

/// The source as a statement's head writes it: a range's ` step s` as
/// `..s`.
fn polydat_shown(written: &str) -> String {
    match written {
        "10..0 step 3" => "10..0..3".to_string(),
        other => other.to_string(),
    }
}

/// A strict build refuses an empty source as it did, with the warning,
/// its reason now in it, as the error, before any fold in it.
#[test]
fn a_strict_build_refuses_an_empty_source() {
    for (source, reason) in [
        (
            "5..5",
            "it starts at 5, which is not below its end 5".to_string(),
        ),
        (
            "(0 - 5)..=(10 + 0) step 5",
            "it starts at 18446744073709551611, which is past its end 10, and its step of 5 \
             walks up, away from it, because its start `(0 - 5)` wrapped: `0 - 5` is \
             18446744073709551611 as u64"
                .to_string(),
        ),
    ] {
        let src =
            format!("input cycle: u64\nfor p in {source} {{\n    x := u64_add(cycle, 1)\n}}\n");
        let expected = format!(
            "`for p in {source}` at line 2, col 1: strict mode: `p in {source}` has no values: \
             {reason}; every composition it takes part in dispenses nothing"
        );
        for engine in every_mode() {
            if let Some(message) = strict_failure(&src, engine) {
                assert_eq!(message, expected, "{engine}");
            }
        }
    }
}

/// The comprehension's warning is in the event log at warning level, so
/// a log's `warnings` hold it, and so is a wrap.
#[test]
fn the_build_warnings_are_warning_events() {
    let src = "input cycle: u64\nfor p in (0 - 5)..10 {\n    x := u64_add(cycle, 1)\n}\n";
    let mut log = CompileEventLog::new();
    polydat::dsl::compile::compile_logged(src, &CompileOptions::default(), &mut log).unwrap();
    let warnings = log.warnings();
    assert!(
        warnings.iter().any(
            |e| matches!(e, CompileEvent::ComprehensionWarning { line: 2, warning, .. }
            if warning.contains("because its start `(0 - 5)` wrapped"))
        ),
        "{warnings:?}"
    );
    assert!(
        warnings.iter().any(|e| matches!(e, CompileEvent::WrappingFold(fold)
            if fold.site == WrapSite::Clause("p in (0 - 5)..10".into()) && fold.result == 18446744073709551611)),
        "{warnings:?}"
    );
    assert!(warnings.iter().all(|e| e.level() == EventLevel::Warning));
    // The message is the warning's text.
    assert!(
        warnings.iter().any(|e| e
            .message()
            .starts_with("clause `p in (0 - 5)..10`: `0 - 5` at line 2, col 1")),
        "{warnings:?}"
    );
}

/// One wrapping operation: its expression, the type it computes in, the
/// wrapped value, and the text after the site and position.
struct Wrap {
    op: WrapOp,
    expr: &'static str,
    written: &'static str,
    value: Value,
    tail: &'static str,
}

fn wraps() -> Vec<Wrap> {
    vec![
        Wrap {
            op: WrapOp::Sub,
            expr: "0 - 5",
            written: "0 - 5",
            value: Value::U64(18446744073709551611),
            tail: " wraps to 18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a signed value",
        },
        Wrap {
            op: WrapOp::Add,
            expr: "18446744073709551615 + 1",
            written: "18446744073709551615 + 1",
            value: Value::U64(0),
            tail: " wraps to 0 as u64; the sum, 18446744073709551616, is past u64::MAX",
        },
        Wrap {
            op: WrapOp::Mul,
            expr: "4294967296 * 4294967296",
            written: "4294967296 * 4294967296",
            value: Value::U64(0),
            tail: " wraps to 0 as u64; the product, 18446744073709551616, is past u64::MAX",
        },
        Wrap {
            op: WrapOp::Sub,
            expr: "-9223372036854775807 - 10",
            written: "(-9223372036854775807) - 10",
            value: Value::I64(9223372036854775799),
            tail: ", which is `-9223372036854775807 - 10`, wraps to 9223372036854775799 as i64; \
                   the difference, -9223372036854775817, is past i64::MIN",
        },
        Wrap {
            op: WrapOp::Add,
            expr: "-9223372036854775807 + -10",
            written: "(-9223372036854775807) + (-10)",
            value: Value::I64(9223372036854775799),
            tail: ", which is `-9223372036854775807 + -10`, wraps to 9223372036854775799 as i64; \
                   the sum, -9223372036854775817, is past i64::MIN",
        },
        Wrap {
            op: WrapOp::Mul,
            expr: "-4294967296 * 4294967296",
            written: "(-4294967296) * 4294967296",
            value: Value::I64(0),
            tail: ", which is `-4294967296 * 4294967296`, wraps to 0 as i64; the product, \
                   -18446744073709551616, is past i64::MIN",
        },
        Wrap {
            op: WrapOp::Neg,
            expr: "-(-9223372036854775807 - 1)",
            written: "-((-9223372036854775807) - 1)",
            value: Value::I64(i64::MIN),
            tail: ", which is `-(-9223372036854775808)`, wraps to -9223372036854775808 as i64; \
                   the negation, 9223372036854775808, is past i64::MAX",
        },
    ]
}

/// An integer sum, difference, product and negation the build folds and
/// that wraps warns in a binding and in a `const`, naming the binding,
/// the operation as written, its operands' values and the wrapped value,
/// on every engine in every mode, and the value is the wrapped one, as
/// it was. A strict build refuses it with the same text.
#[test]
fn a_fold_that_wraps_warns_in_a_binding_and_a_const() {
    for wrap in wraps() {
        for modifier in ["", "const "] {
            let src = format!(
                "input cycle: u64\n{modifier}x := {}\ny := u64_add(cycle, 1)\n",
                wrap.expr
            );
            let col = 6 + modifier.len();
            let expected = format!(
                "binding `x`: `{}` at line 2, col {col}{}",
                wrap.written, wrap.tail
            );
            for engine in every_mode() {
                let Some((mut kernel, warnings)) = build(&src, engine) else {
                    continue;
                };
                assert_eq!(
                    warnings,
                    std::slice::from_ref(&expected),
                    "{engine}:\n{src}"
                );
                kernel.put_coordinates(&[7]);
                assert_eq!(kernel.pull("x"), wrap.value, "{engine}:\n{src}");
                assert_eq!(kernel.pull("y"), Value::U64(8), "{engine}");
                let refused = strict_failure(&src, engine);
                if let Some(message) = refused {
                    assert!(
                        message.ends_with(&format!("strict mode: {expected}")),
                        "{engine}: {message}"
                    );
                }
            }
            // The ledger's warning is the fold, structured.
            let ledger = CompileLedger::new();
            polydat::dsl::compile(&src, &CompileOptions::default().ledger(ledger.clone())).unwrap();
            match ledger.build_warnings().as_slice() {
                [BuildWarning::WrappingFold(fold)] => {
                    assert_eq!(fold.op, wrap.op);
                    assert_eq!(fold.site, WrapSite::Binding("x".into()));
                }
                other => panic!("{other:?}"),
            }
        }
    }
}

/// A fold that wraps in a range's bound warns at the clause, and a
/// range it empties says so.
#[test]
fn a_fold_that_wraps_warns_in_a_range_bound() {
    for wrap in wraps() {
        let src = format!(
            "input cycle: u64\nfor p in 0..({}) {{\n    x := u64_add(cycle, 1)\n}}\n",
            wrap.expr
        );
        for engine in every_mode() {
            let Some((_, warnings)) = build(&src, engine) else {
                continue;
            };
            let clause = format!(
                "clause `p in 0..({})`: `{}` at line 2, col 1{}",
                wrap.expr, wrap.written, wrap.tail
            );
            assert!(
                warnings.contains(&clause),
                "{engine}:\n{src}\n{warnings:#?}"
            );
        }
    }
}

/// A fold that does not wrap, an explicit wrapping node, and arithmetic
/// over values known only at run time warn of nothing, at build or while
/// the program runs and traverses, and compute what they did.
#[test]
fn no_warning_without_a_wrapping_fold() {
    let src = "input cycle: u64\nextern n: u64 = 0\nconst a := 5 - 3\nconst b := -5\n\
               c := 2 * 3 + a\nd := u64_sub(0, 5)\ne := sum_u64(18446744073709551615, 1)\n\
               f := i64_neg(-9223372036854775807 - 1)\ng := cycle - 5\nh := n - 5\n\
               for k in (10 - 5)..(10 + 0) {\n    v := k - 7\n}\nfor j in 0..{a} {\n    w := j - 9\n}\n";
    for engine in every_mode() {
        let Some((mut kernel, warnings)) = build(src, engine) else {
            continue;
        };
        assert_eq!(warnings, Vec::<String>::new(), "{engine}");
        kernel.put_coordinates(&[0]);
        assert_eq!(kernel.pull("c"), Value::U64(8), "{engine}");
        assert_eq!(
            kernel.pull("d"),
            Value::U64(18446744073709551611),
            "{engine}"
        );
        assert_eq!(kernel.pull("e"), Value::U64(0), "{engine}");
        assert_eq!(kernel.pull("f"), Value::I64(i64::MIN), "{engine}");
        assert_eq!(
            kernel.pull("g"),
            Value::U64(18446744073709551611),
            "{engine}"
        );
        assert_eq!(
            kernel.pull("h"),
            Value::U64(18446744073709551611),
            "{engine}"
        );
        let traversed = kernel.traverse_all().expect("the traversals run");
        drop(traversed);
        assert!(
            kernel.ledger().build_warnings().is_empty(),
            "{engine}: {:?}",
            kernel.ledger().build_warnings()
        );
    }
}

/// A wrap in a module body is the module's binding's, once for the place
/// it is written however many calls inline it; one in a tile's hole is
/// the tile's, and one in a projection body is the tile's, at the tile.
#[test]
fn a_wrap_is_placed_where_it_is_written() {
    let src = "input cycle: u64\nconst n := 0\nm(q: u64) -> (r: u64) := {\n    r := q + (0 - 5)\n}\n\
               z := m(cycle)\nz2 := m(cycle)\ntile t := { ${n - 7} @for k in 1..3 { ${n - 8} } }\n";
    for engine in every_mode() {
        let Some((_, mut warnings)) = build(src, engine) else {
            continue;
        };
        // The projection body compiles as the tile lowers, ahead of the
        // tile's own holes; the order is the compile's.
        warnings.sort();
        assert_eq!(
            warnings,
            [
                "binding `r` of module `m`: `0 - 5` at line 4, col 15 wraps to \
                 18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a signed value",
                "tile `t`: `n - 7` at line 8, col 1, which is `0 - 7`, wraps to \
                 18446744073709551609 as u64; write `-7` or `to_i64(n) - 7` for a signed value",
                "tile `t`: `n - 8` at line 8, col 1, in a projection body, which is `0 - 8`, \
                 wraps to 18446744073709551608 as u64; write `-8` or `to_i64(n) - 8` for a \
                 signed value",
            ],
            "{engine}"
        );
    }
}

/// The binary's output, for a program written under the test target's
/// own directory.
fn binary(args: &[&str], name: &str, src: &str) -> (bool, String, String) {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("build_warnings");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.polydat"));
    std::fs::write(&path, src).unwrap();
    let mut all: Vec<&str> = args.to_vec();
    all.insert(1, path.to_str().unwrap());
    let out = Command::new(env!("CARGO_BIN_EXE_polydat"))
        .args(&all)
        .output()
        .expect("polydat binary runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

const CLI_SRC: &str = "input cycle: u64\nfor k in (0 - 5)..=(10 + 0) step 5 {\n    v := k\n}\n";

const CLI_EMPTY: &str = "`for k in (0 - 5)..=(10 + 0) step 5` at line 2, col 1: `k in (0 - 5)..=(10 + 0) \
                         step 5` has no values: it starts at 18446744073709551611, which is past its \
                         end 10, and its step of 5 walks up, away from it, because its start `(0 - 5)` \
                         wrapped: `0 - 5` is 18446744073709551611 as u64; every composition it takes \
                         part in dispenses nothing";

const CLI_WRAP: &str = "clause `k in (0 - 5)..=(10 + 0) step 5`: `0 - 5` at line 2, col 1 wraps to \
                        18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a signed value";

/// `check` prints each warning on stderr and `ok` on stdout; `--report
/// json --stats` counts and lists them; `--strict` refuses the program.
#[test]
fn check_prints_the_build_warnings() {
    let (ok, stdout, stderr) = binary(&["check"], "check", CLI_SRC);
    assert!(ok, "{stderr}");
    assert!(stdout.starts_with("ok: "), "{stdout}");
    assert_eq!(
        stderr.lines().collect::<Vec<_>>(),
        [
            format!("warning: {CLI_EMPTY}"),
            format!("warning: {CLI_WRAP}")
        ],
        "{stderr}"
    );
    let (ok, stdout, _) = binary(
        &["check", "--report", "json", "--stats"],
        "check_json",
        CLI_SRC,
    );
    assert!(ok);
    let json: serde_json::Value = serde_json::from_str(stdout.trim()).expect("one JSON object");
    assert_eq!(json["stats"]["warnings"], 2, "{json}");
    assert_eq!(
        json["stats"]["build_warnings"],
        serde_json::json!([CLI_EMPTY, CLI_WRAP]),
        "{json}"
    );
    let (ok, _, stderr) = binary(&["check", "--strict"], "check_strict", CLI_SRC);
    assert!(!ok);
    assert!(
        stderr.contains("strict mode: `k in (0 - 5)..=(10 + 0) step 5` has no values"),
        "{stderr}"
    );
}

/// `run` prints the warnings on stderr ahead of its report of the
/// traversal's activations, and `-q` prints none.
#[test]
fn run_prints_the_build_warnings_unless_quiet() {
    let (ok, _, stderr) = binary(&["run", "--cycles", "1"], "run", CLI_SRC);
    assert!(ok, "{stderr}");
    let lines: Vec<&str> = stderr.lines().collect();
    assert_eq!(lines[0], format!("warning: {CLI_EMPTY}"), "{stderr}");
    assert_eq!(lines[1], format!("warning: {CLI_WRAP}"), "{stderr}");
    assert!(lines[2].ends_with("(0 activations)"), "{stderr}");
    let (ok, _, stderr) = binary(&["run", "--cycles", "1", "-q"], "run_quiet", CLI_SRC);
    assert!(ok);
    assert!(!stderr.contains("warning:"), "{stderr}");
}

/// `explain` lists the warnings under `== warnings ==` as text, once
/// each, and not on stderr.
#[test]
fn explain_lists_the_build_warnings() {
    let (ok, stdout, stderr) = binary(&["explain"], "explain", CLI_SRC);
    assert!(ok, "{stderr}");
    let section = stdout
        .split("== warnings ==\n")
        .nth(1)
        .expect("a warnings section");
    assert_eq!(
        section.lines().collect::<Vec<_>>(),
        [format!("  {CLI_EMPTY}"), format!("  {CLI_WRAP}")],
        "{stdout}"
    );
    assert!(!stderr.contains("warning:"), "{stderr}");
}

/// Every entry of the degenerate-composition catalog (comprehension_forms.md
/// §5.8) reaches the ledger, as the empty source does, on every engine.
#[test]
fn every_degenerate_composition_is_on_the_ledger() {
    for (source, warning) in [
        (
            "k in 1..5 order extrema/1",
            "`Extrema` over a one-axis input collapses to its ends; use `Lex` with a \
             truncation, or restate over a multi-axis cartesian",
        ),
        (
            "k in 1..5 order lhs/2",
            "`Lhs` over a one-axis input is `Shuffle`; say `Shuffle`",
        ),
        (
            "k in 1..10 where true",
            "the filter is always true; drop it",
        ),
        (
            "k in 1..10 where false",
            "the filter is always false; the comprehension dispenses nothing",
        ),
        (
            "[ for k in 1..4 ]",
            "`union` over one child is that child; the wrapper adds nothing",
        ),
    ] {
        let src = format!("input cycle: u64\nfor {source} {{\n    x := u64_add(cycle, 1)\n}}\n");
        for engine in every_mode() {
            let Some((_, warnings)) = build(&src, engine) else {
                continue;
            };
            assert_eq!(warnings.len(), 1, "{engine}: {warnings:?}");
            assert!(
                warnings[0].starts_with("`for ") && warnings[0].ends_with(warning),
                "{engine}: {warnings:?}"
            );
        }
    }
}

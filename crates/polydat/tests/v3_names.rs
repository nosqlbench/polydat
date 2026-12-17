// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A name a comprehension reads that nothing binds (comprehension_forms.md
//! §5 V3, polydat_grammar.md §14) is refused at build, under every pragma
//! and under a strict host or not: in a predicate, a range bound, a
//! generator's argument and a whole source, in a traversal, a producer
//! binding, a `for` body and a module body, on every engine. The refusal
//! names the statement, where it is, each such name with where it is
//! read, and the nearest known name. A name the scope has that holds
//! None at run time is not unbound, and reads None.

use polydat::dsl::compile::{CompileOptions, compile};
use polydat::iteration::comprehension::ValidationError;
use polydat::{Engine, JitMode, Provenance};

fn engines() -> Vec<Engine> {
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        engines.push(Engine::Native(Provenance::Auto));
        engines.push(Engine::PureNative(Provenance::PushPull));
    }
    engines
}

/// Compile `src` on `engine`, with the host's `CompileOptions::strict`
/// set to `host_strict`, and return the refusal.
fn refusal(src: &str, engine: Engine, host_strict: bool) -> String {
    let options = CompileOptions::default().strict(host_strict).engine(engine);
    match compile(src, &options) {
        Ok(_) => panic!("{engine}: compiles (host strict: {host_strict})\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// Assert that `src` is refused with a V3 refusal naming `name`.
fn refused(src: &str, engine: Engine, name: &str) {
    for host_strict in [false, true] {
        let err = refusal(src, engine, host_strict);
        assert!(err.contains("V3:"), "{engine}: {err}");
        assert!(err.contains(&format!("`{name}`")), "{engine}: {err}");
    }
}

/// Each statement reads `zz` (or `s1`), which nothing binds, in a
/// predicate, a bound, a generator's argument or a whole source.
const CASES: &[&str] = &[
    "k in 1..6 where {k} > {zz}",
    // `||` would decide the first tuple before reading `zz`: the read is
    // refused all the same.
    "k in 1..6 where {k} == 1 || {k} > {zz}",
    // A bare word is a name, which nothing binds.
    "k in 1..4 where {k} != s1",
    "k in 0..zz",
    "k in 0..{zz}",
    "k in pow2({zz})",
    "k in 1..4, j in pow2({zz})",
    "k in zz",
];

/// The name a case reads that nothing binds.
fn unbound(text: &str) -> &'static str {
    if text.contains("s1") { "s1" } else { "zz" }
}

/// Every case is refused in a traversal, under no pragma, under
/// `strict_values`, under `strict`, and under a strict host.
#[test]
fn an_unbound_name_is_refused_under_every_pragma_on_every_engine() {
    for engine in engines() {
        for text in CASES {
            for pragma in ["", "pragma strict_values\n", "pragma strict\n"] {
                let src = format!(
                    "{pragma}input cycle: u64\nfor {text} {{\n    s := u64_add(k, 1)\n}}\n"
                );
                refused(&src, engine, unbound(text));
            }
        }
    }
}

/// The refusal names the statement, where it is, each unbound name, and
/// where the comprehension reads it, and suggests the nearest name the
/// comprehension binds or the scope has, as the place it is read reads a
/// name.
#[test]
fn the_refusal_names_each_unbound_name_its_read_site_and_the_nearest_name() {
    let src = "input cycle: u64\nlimit := 3\n\
               for k in 1..4, j in pow2({zz}) where {k} > {limt} && {k} != s1 {\n    \
               s := u64_add(k, 1)\n}\n";
    for engine in engines() {
        let err = refusal(src, engine, false);
        for part in [
            "`for k in 1..4, j in pow2({zz}) where {k} > {limt} && {k} != s1` at line 3, col 1",
            "V3: `zz` read by clause 'j' in `pow2({zz})`",
            "`limt` read by predicate `{k} > {limt} && {k} != s1`",
            "`s1` read by predicate",
            "are bound neither by the comprehension nor by the scope it is evaluated in",
            "did you mean `{limit}` for `limt`?",
            "as in `\"s1\"`",
        ] {
            assert!(err.contains(part), "{engine}: {part} not in {err}");
        }
        // `zz` and `s1` are near no known name, so nothing is suggested
        // for them.
        assert!(
            !err.contains("for `zz`") && !err.contains("for `s1`"),
            "{err}"
        );
    }
    // A source's name is suggested bare, as a source reads it.
    let src = "input cycle: u64\nlimit := 3\nfor k in 0..limt {\n    s := k\n}\n";
    for engine in engines() {
        let err = refusal(src, engine, false);
        assert!(
            err.ends_with(
                "V3: `limt` read by clause 'k' in `0..limt` is bound neither by the \
                           comprehension nor by the scope it is evaluated in; did you mean \
                           `limit`?"
            ),
            "{engine}: {err}"
        );
    }
}

/// A producer binding is refused as a traversal is, and so is a
/// traversal over a producer whose derivation reads an unbound name.
#[test]
fn a_producer_is_refused_as_a_traversal_is() {
    for engine in engines() {
        for text in CASES {
            let src = format!(
                "input cycle: u64\nsweep := for {text}\nfor sweep {{\n    s := u64_add(k, 1)\n}}\n"
            );
            refused(&src, engine, unbound(text));
            let err = refusal(&src, engine, false);
            assert!(err.starts_with("`sweep := for "), "{engine}: {err}");
        }
        let src = "input cycle: u64\nsweep := for k in 1..6\n\
                   for sweep where {k} > {zz} {\n    s := u64_add(k, 1)\n}\n";
        refused(src, engine, "zz");
    }
    // A name the scope has is one the producer's stream refuses to read,
    // because a stream has no scope.
    let mut kernel = polydat::dsl::compile_interpreter(
        "input cycle: u64\nsweep := for k in 1..6 where {k} > {cycle}\n",
        &CompileOptions::default(),
    )
    .unwrap();
    let sweep = kernel.pull_ref("sweep").clone();
    let Err(err) = sweep.as_streamer().unwrap().coordinate_stream() else {
        panic!("a predicate over a scope's name streams")
    };
    assert!(
        matches!(err, ValidationError::PredicateContextRequired { ref references, .. }
            if references == &["cycle".to_string()]),
        "{err}"
    );
}

/// A `for` body's comprehension is refused as the program's is, with or
/// without a pragma in either scope.
#[test]
fn a_for_body_is_checked_as_the_program_is() {
    let nested = |outer: &str, inner: &str| {
        format!(
            "{outer}input cycle: u64\n\
             for k in 1..3 {{\n    \
             {inner}for j in pow2({{zz}}) {{\n        t := j\n    }}\n    \
             s := k\n}}\n"
        )
    };
    for engine in engines() {
        for (outer, inner) in [
            ("", ""),
            ("", "pragma strict\n    "),
            ("pragma strict\n", ""),
        ] {
            refused(&nested(outer, inner), engine, "zz");
        }
    }
}

/// A module body's producer is refused under its own pragmas or none,
/// in a strict host or not.
#[test]
fn a_module_is_checked_as_the_program_is() {
    let program = |host: &str, module: &str| {
        format!(
            "{host}input cycle: u64\n\
             m(a: u64) -> (out: u64) := {{\n\
                 {module}p := for k in 1..4 where {{k}} > {{zz}}\n\
                 out := a\n\
             }}\n\
             s := m(a: cycle)\n"
        )
    };
    for engine in engines() {
        for (host, module) in [("", ""), ("", "pragma strict\n"), ("pragma strict\n", "")] {
            let src = program(host, module);
            refused(&src, engine, "zz");
            let err = refusal(&src, engine, false);
            assert!(
                err.contains("producer 'p' inside module 'm'"),
                "{engine}: {err}"
            );
        }
    }
}

/// A value bound to None is not a name nothing binds: an extern with no
/// default compiles, and reads None until the host sets it, so a
/// predicate that reads it keeps only what it decides before the read.
#[test]
fn a_scope_name_bound_to_none_reads_none() {
    let src = "input cycle: u64\nextern limit: u64\n\
               for k in 1..6 where {k} == 1 || {k} > {limit} {\n    s := u64_add(k, 1)\n}\n";
    for engine in engines() {
        let mut kernel = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        kernel.put_coordinates(&[2]);
        let mut stream = kernel.traverse(0).unwrap();
        let mut ks = Vec::new();
        while let Some(activation) = stream.advance().unwrap() {
            let k = activation
                .bindings
                .iter()
                .find(|(n, _)| n == "k")
                .map(|(_, v)| v.as_u64())
                .expect("every tuple binds k");
            ks.push(k);
        }
        assert_eq!(ks, vec![1], "{engine}");
    }
}

/// A program with a vector `xs` and a number `n`, then `line`.
fn over_xs_and_n(line: &str) -> String {
    format!("input cycle: u64\nxs := [1, 2, 3]\nn := 1\n{line}\n")
}

/// A placeholder after a path's dot stands in a member's place, with
/// whitespace between them or not, as the language reads `xs . n` as
/// `xs.n` (polydat_grammar.md §11.1): it is no whole operand, so V3
/// reads no member wire of it (`xs__n`), and a source that holds one is
/// refused as the syntax error it is, naming the text as written, as
/// `xs.{n}` is.
#[test]
fn a_placeholder_after_a_path_s_dot_is_no_member_read() {
    // A fold's source, refused where `sum_of` builds its fold, and the
    // parser's complaint: an identifier after a name's dot, an
    // expression where a placeholder opens the text.
    let fold = |source: &str, expected: &str| {
        (
            over_xs_and_n(&format!(
                "s := sum_of(for x in vec_tail({source}), map: to_f64(_))"
            )),
            format!(
                "in `sum_of` called at line 4, col 6: reducers.polydat line 161, col 10: \
                 `fold`: its source `for x in vec_tail({source})`: element 'x': cannot type \
                 generator `vec_tail({source})`: expected {expected}, got `{{` at line 4, \
                 col 13 (comprehension_forms.md §9.5.5)"
            ),
        )
    };
    let traversal = |source: &str, expected: &str| {
        (
            over_xs_and_n(&format!("for x in {source} {{\n    s := u64_add(x, 1)\n}}")),
            format!(
                "`for x in {source}` at line 4, col 1: element 'x': cannot type generator \
                 `{source}`: expected {expected}, got `{{` at line 4, col 1"
            ),
        )
    };
    let mut cases = Vec::new();
    for source in ["xs. {n}", "xs.{n}", "xs .{n}", "xs . {n}"] {
        cases.push(fold(source, "identifier"));
        cases.push(traversal(source, "identifier"));
        cases.push(traversal(&format!("xs[{source}]"), "identifier"));
    }
    for source in ["{xs}.{n}", "{xs} . {n}"] {
        cases.push(fold(source, "expression"));
        cases.push(traversal(source, "expression"));
    }
    for engine in engines() {
        for (src, want) in &cases {
            assert_eq!(&refusal(src, engine, false), want, "{engine}\n{src}");
        }
    }
}

/// The same placeholder in a predicate is refused at build, naming the
/// predicate as written and no wire the compiler made, with whitespace
/// around the dot or not. A bare `xs. n` is the member read `xs.n` it
/// spells, refused as `xs` has no member `n`.
#[test]
fn a_placeholder_after_a_path_s_dot_in_a_predicate_names_what_is_written() {
    for engine in engines() {
        for operand in ["xs. {n}", "xs.{n}", "xs .{n}", "xs . {n}", "{xs} . {n}"] {
            let src = over_xs_and_n(&format!(
                "for x in xs where {{x}} > {operand} {{\n    s := u64_add(x, 1)\n}}"
            ));
            let err = refusal(&src, engine, false);
            assert!(
                err.starts_with(&format!(
                    "`for x in xs where {{x}} > {operand}` at line 4, col 1: the predicate \
                     `{{x}} > {operand}` is no expression: expected identifier"
                )),
                "{engine}: {err}"
            );
            assert!(
                !err.contains("__") && !err.contains("operand"),
                "{engine}: {err}"
            );
        }
        for source in ["xs. n", "xs . n"] {
            let src = over_xs_and_n(&format!("for x in {source} {{\n    s := u64_add(x, 1)\n}}"));
            assert_eq!(
                refusal(&src, engine, false),
                format!(
                    "`for x in {source}` at line 4, col 1: `xs.n`: `xs` is neither a record \
                     nor a cursor in this scope, so it has no `n`"
                ),
                "{engine}"
            );
        }
    }
}

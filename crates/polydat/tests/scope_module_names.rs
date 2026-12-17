// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What a scope module built under a parent reads (polydat_grammar.md
//! §4, scope_model.md §3).
//!
//! A module built under a parent reads only the names the parent or the
//! module itself declares, as a `for` body does: a name read and
//! declared nowhere is refused at build, naming the name, the binding
//! that reads it, and the nearest known name. A dotted projection of an
//! enclosing scope's cursor (`q.ordinal`) resolves in the module as a
//! plain name of the parent does, to the parent's projection wire. A
//! builder that infers coordinates (`SubcontextBuilder::infer_coordinates`)
//! takes a name declared nowhere as the module's own `u64` coordinate, as
//! a program does, and `strict` still refuses it. Each
//! rule is checked on every path that builds a module under a parent and
//! on every engine and provenance mode, parent and child.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::kernel::subcontext::{
    BodyFragment, Child, ContractViolation, PolydatMatter, RootMarker, ScopeModule, SourceContext,
    SubcontextBuilder, wrap_root_kernel,
};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine, in each of its modes, that the build offers.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::Push),
        Engine::Closures(Provenance::Pull),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::Pull),
        Engine::Native(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

fn compile(src: &str, engine: Engine) -> Box<dyn Kernel> {
    polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

/// A module of `source` built under `parent` through
/// [`SubcontextBuilder::under`].
fn build(
    parent: &dyn Kernel,
    source: &str,
) -> Result<ScopeModule<Child<RootMarker>>, ContractViolation> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("child"));
    b.body(BodyFragment::PolydatSource(source.to_string()));
    b.finalize()
}

/// [`build`], instantiated under `parent` on `engine`.
fn child(parent: &dyn Kernel, source: &str, engine: Engine) -> Box<dyn Kernel> {
    build(parent, source)
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
        .instantiate_under(parent, engine, &[])
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

/// The refusal text of a module build.
fn refusal(result: Result<impl std::fmt::Debug, ContractViolation>) -> String {
    match result {
        Ok(built) => panic!("expected a refusal, built {built:?}"),
        Err(e) => e.to_string(),
    }
}

const PARENT: &str = "input cycle: u64\nseed := cycle * 3\n";
const TYPO: &str = "y := cycle + sede\n";
const TYPO_REFUSAL: &str = "compile error: `sede` read by `y` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; did you mean `seed`?; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it";

/// The nmbrs report: a typo for a parent name in a module built under
/// the parent is refused, where it compiled to an inferred `u64`
/// coordinate that nothing wrote.
#[test]
fn a_name_declared_nowhere_is_refused_with_the_nearest_name() {
    for engine in engines() {
        let parent = compile(PARENT, engine);
        assert_eq!(
            refusal(build(parent.as_ref(), TYPO)),
            TYPO_REFUSAL,
            "{engine}"
        );
    }
}

/// Every path that builds a module under a parent refuses it alike:
/// the source builder, statements, the untyped matter path, a typed
/// root's builder and an op template's result bindings.
#[test]
fn every_path_that_builds_under_a_parent_refuses_it() {
    for engine in engines() {
        let parent = compile(PARENT, engine);

        let statements = polydat::dsl::parse_polydat(TYPO)
            .expect("parses")
            .statements;
        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.body(BodyFragment::Statements(statements));
        assert_eq!(refusal(b.finalize()), TYPO_REFUSAL, "{engine}: statements");

        let matter = PolydatMatter::builder()
            .label("child")
            .source(TYPO)
            .build()
            .expect("matter");
        assert_eq!(
            refusal(matter.build_under(parent.as_ref()).map(|_| ())),
            TYPO_REFUSAL,
            "{engine}: matter"
        );

        let root = wrap_root_kernel(compile(PARENT, engine), "root");
        let mut b = root.subcontext_builder();
        b.body(BodyFragment::PolydatSource(TYPO.into()));
        assert_eq!(refusal(b.finalize()), TYPO_REFUSAL, "{engine}: typed root");

        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.add_result_bindings("checked := ok && sede > 0")
            .expect("result bindings parse");
        let text = refusal(b.finalize());
        assert!(
            text.contains("`sede` read by `checked` at line 1, col 1 is declared neither")
                && text.contains("did you mean `seed`?"),
            "{engine}: result bindings: {text}"
        );
    }
}

/// Several names, each with where it is read and its own suggestion.
#[test]
fn several_names_are_refused_together() {
    let parent = compile(PARENT, Engine::Interpreter(JitMode::Auto));
    let text = refusal(build(parent.as_ref(), "a := sede\nb := cycel + zzz\n"));
    assert!(
        text.starts_with(
            "compile error: `cycel` read by `b` at line 2, col 1, `sede` read by `a` at line 1, col 1, `zzz` read by `b` at line 2, col 1 are declared neither by this module nor by the scope this module is built under; did you mean `cycle` for `cycel`, `seed` for `sede`?"
        ),
        "{text}"
    );
}

/// A name the parent has still reaches the module; one the module
/// declares itself is its own; and a top-level program, with no parent,
/// still takes a name it reads and declares nowhere as an input.
#[test]
fn a_declared_or_parent_name_still_resolves() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(PARENT, parent_engine);
            parent.put_coordinates(&[4]);
            assert_eq!(parent.pull("seed"), Value::U64(12), "{pair}");

            let mut c = child(parent.as_ref(), "y := cycle + seed\n", child_engine);
            c.put_coordinates(&[4]);
            assert_eq!(c.pull("y"), Value::U64(16), "{pair}: the parent's name");

            // A parent's extern and const reach the module by value.
            let mut with_fixed = compile(
                "input cycle: u64\nextern base: u64 = 7\nconst k := 5\n",
                parent_engine,
            );
            with_fixed.put_coordinates(&[4]);
            let mut c = child(with_fixed.as_ref(), "z := base + k + cycle\n", child_engine);
            c.put_coordinates(&[4]);
            assert_eq!(c.pull("z"), Value::U64(16), "{pair}: an extern and a const");

            let mut c = child(
                parent.as_ref(),
                "extern sede: u64 = 5\ny := cycle + sede\n",
                child_engine,
            );
            c.put_coordinates(&[4]);
            assert_eq!(c.pull("y"), Value::U64(9), "{pair}: the module's extern");

            let mut c = child(
                parent.as_ref(),
                "input (cycle: u64, sede: u64)\ny := cycle + sede\n",
                child_engine,
            );
            c.put_coordinates(&[4, 2]);
            assert_eq!(c.pull("y"), Value::U64(6), "{pair}: the module's input");
        }
        let mut top = compile(TYPO, parent_engine);
        top.put_coordinates(&[4, 1]);
        assert_eq!(
            top.input_names(),
            vec!["cycle".to_string(), "sede".to_string()],
            "{parent_engine}: a program still infers"
        );
    }
}

const CURSOR_PARENT: &str = "input cycle: u64\ncursor q = range(0, 100)\nv := q.ordinal\n";

/// The nmbrs report: a child reads the parent's cursor projection by its
/// dotted name, where it was refused as a projection of no cursor.
#[test]
fn a_child_reads_an_enclosing_cursor_s_projection() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(CURSOR_PARENT, parent_engine);
            parent
                .set_input("q__ordinal", Value::U64(7))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(parent.pull("v"), Value::U64(7), "{pair}");
            let mut c = child(parent.as_ref(), "p := q.ordinal + 1\n", child_engine);
            assert_eq!(c.pull("p"), Value::U64(8), "{pair}");
        }
    }
}

/// A `for` body in a module reads the parent's cursor projection: the
/// module carries it, and the body's cascade takes it from the module.
#[test]
fn a_for_body_in_a_module_reads_the_parent_s_projection() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(CURSOR_PARENT, parent_engine);
            parent
                .set_input("q__ordinal", Value::U64(30))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut c = child(
                parent.as_ref(),
                "input cycle: u64\nfor x in 0..2 {\n  z := x + q.ordinal\n}\n",
                child_engine,
            );
            c.put_coordinates(&[0]);
            let stream = c.traverse(0).unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut got = Vec::new();
            for index in 0..stream.len() {
                let mut act = stream
                    .activation_on(index, child_engine)
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                act.for_each_cycle(|_, kernel| got.push(kernel.pull("z")));
            }
            assert_eq!(got, vec![Value::U64(30), Value::U64(31)], "{pair}");
        }
    }
}

/// A projection the parent never reads itself is still supplied: a
/// cursor's projections are its scope's wires whether or not it reads
/// them.
#[test]
fn a_projection_the_parent_never_reads_is_supplied() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(
                "input cycle: u64\ncursor q = range(0, 100)\nw := cycle + 1\n",
                parent_engine,
            );
            parent
                .set_input("q__ordinal", Value::U64(21))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut c = child(parent.as_ref(), "p := q.ordinal * 2\n", child_engine);
            assert_eq!(c.pull("p"), Value::U64(42), "{pair}");
        }
    }
}

/// Two levels: a grandchild reads the grandparent's cursor projection
/// through the middle scope, which carries it because it reads it.
#[test]
fn a_projection_resolves_through_two_levels() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(CURSOR_PARENT, parent_engine);
            root.set_input("q__ordinal", Value::U64(5))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut middle = child(root.as_ref(), "m := q.ordinal * 10\n", child_engine);
            assert_eq!(middle.pull("m"), Value::U64(50), "{pair}: the middle");
            let mut leaf = child(middle.as_ref(), "g := q.ordinal + m\n", child_engine);
            assert_eq!(leaf.pull("g"), Value::U64(55), "{pair}: the grandchild");
        }
    }
}

/// The refusals: a base that is a cursor in no enclosing scope, a
/// projection the parent's cursor lacks, and, two levels down, one the
/// middle scope does not carry, each naming the scope the cursor was
/// found in.
#[test]
fn a_projection_of_no_cursor_or_one_it_lacks_is_refused() {
    for engine in engines() {
        let parent = compile(CURSOR_PARENT, engine);
        assert_eq!(
            refusal(build(parent.as_ref(), "p := r.ordinal\n")),
            "compile error: `r.ordinal` at line 1, col 6: `r` is neither a record nor a cursor in this scope, so it has no `ordinal`, and no scope around it declares a cursor `r`",
            "{engine}"
        );
        assert_eq!(
            refusal(build(parent.as_ref(), "p := q.bogus\n")),
            "compile error: `q.bogus` at line 1, col 6: cursor `q` of the scope this module is built under has no projection `bogus`; its projections are `ordinal`, `partitions`; a cursor declared `over` a partition also has `cursor`",
            "{engine}"
        );
        let middle = child(parent.as_ref(), "m := q.ordinal * 10\n", engine);
        assert_eq!(
            refusal(build(middle.as_ref(), "g := q.bogus\n")),
            "compile error: `q.bogus` at line 1, col 6: `q` reaches the scope this module is built under as a cursor of a scope around it, which carries only `q.ordinal` of it, the projections its own body reads, and not `q.bogus`; read `q.bogus` in the scope this module is built under too, so it is carried",
            "{engine}"
        );
    }
}

/// A `for` body reads an enclosing cursor's projection by the shared
/// cascade, and is refused one the cursor lacks naming the scope the
/// traversal opens in.
#[test]
fn a_for_body_names_the_scope_of_an_enclosing_cursor() {
    let src = "input cycle: u64\ncursor q = range(0, 100)\nv := q.ordinal\nfor x in 0..3 {\n  y := x + q.bogus\n}\n";
    let err = polydat::dsl::compile(src, &CompileOptions::default())
        .err()
        .expect("refused")
        .to_string();
    assert!(
        err.ends_with(
            "`q.bogus` at line 5, col 12: cursor `q` of the scope `for x in 0..3` at line 4, col 1 opens in has no projection `bogus`; its projections are `ordinal`, `partitions`; a cursor declared `over` a partition also has `cursor`"
        ),
        "{err}"
    );
    let src = "input cycle: u64\nfor x in 0..3 {\n  y := x + r.ordinal\n}\n";
    let err = polydat::dsl::compile(src, &CompileOptions::default())
        .err()
        .expect("refused")
        .to_string();
    assert!(
        err.ends_with(
            "`r.ordinal` at line 3, col 12: `r` is neither a record nor a cursor in this scope, so it has no `ordinal`, and no scope around it declares a cursor `r`"
        ),
        "{err}"
    );
}

/// [`build`] with [`SubcontextBuilder::infer_coordinates`] set to
/// `infer`, under `options`.
fn build_inferring(
    parent: &dyn Kernel,
    source: &str,
    infer: bool,
    options: CompileOptions,
) -> Result<ScopeModule<Child<RootMarker>>, ContractViolation> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("child"))
        .with_compile_options(options)
        .infer_coordinates(infer)
        .body(BodyFragment::PolydatSource(source.to_string()));
    b.finalize()
}

/// [`build_inferring`] with the option on, instantiated under `parent`
/// on `engine`.
fn inferring_child(parent: &dyn Kernel, source: &str, engine: Engine) -> Box<dyn Kernel> {
    build_inferring(parent, source, true, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
        .instantiate_under(parent, engine, &[])
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

/// The nmbrs workload root: an extern and no coordinates.
const ROOT: &str = "extern seed: u64 = 0\nroot_x := seed + 1\n";
/// The nmbrs phase: reads `cycle`, which nothing declares, and the
/// root's `seed`.
const PHASE: &str = "id := hash(cycle + seed)\n";

/// The nmbrs report: a phase built under a root with no coordinates
/// infers `cycle` as its own coordinate when the builder infers
/// coordinates, and reads the root's `seed`; the value is the one a
/// program of the phase gives with both written.
#[test]
fn a_module_that_infers_coordinates_takes_an_undeclared_name_as_one() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(ROOT, parent_engine);
            assert_eq!(parent.coord_count(), 0, "{pair}");
            parent
                .set_input("seed", Value::U64(9))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut c = inferring_child(parent.as_ref(), PHASE, child_engine);
            assert_eq!(
                c.input_names(),
                vec!["cycle".to_string(), "seed".to_string()],
                "{pair}"
            );
            assert_eq!(c.coord_count(), 1, "{pair}: `cycle` is the coordinate");
            c.put_coordinates(&[4]);
            let mut top = compile(PHASE, child_engine);
            top.put_coordinates(&[4, 9]);
            assert_eq!(c.pull("id"), top.pull("id"), "{pair}: the root's `seed`");
            c.put_coordinates(&[5]);
            top.put_coordinates(&[5, 9]);
            assert_eq!(
                c.pull("id"),
                top.pull("id"),
                "{pair}: the host positions `cycle`"
            );
        }
    }
}

/// Without the option the phase is refused, as since 0.16.1; under
/// `strict` it is refused with the option too.
#[test]
fn without_the_option_or_under_strict_the_name_is_refused() {
    for engine in engines() {
        let parent = compile(ROOT, engine);
        assert_eq!(
            refusal(build_inferring(
                parent.as_ref(),
                PHASE,
                false,
                CompileOptions::default()
            )),
            "compile error: `cycle` read by `id` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it",
            "{engine}: off"
        );
        let strict = CompileOptions::default().strict(true);
        assert_eq!(
            refusal(build_inferring(
                parent.as_ref(),
                "input a: u64\nx := a + b\n",
                true,
                strict.clone()
            )),
            "compile error: strict mode: `b` is read and not declared; declare each (`input b: u64`, an `extern`, or a binding)",
            "{engine}: strict"
        );
        assert!(
            refusal(build_inferring(parent.as_ref(), PHASE, true, strict)).contains("strict mode"),
            "{engine}: strict, no input"
        );
    }
}

/// The option is a compile option: the builder's setter and the
/// options' field are one value, the last one set.
#[test]
fn the_option_set_on_the_compile_options_is_the_builder_s() {
    let engine = Engine::Interpreter(JitMode::Auto);
    let parent = compile(ROOT, engine);
    let module = build_inferring(
        parent.as_ref(),
        PHASE,
        false,
        CompileOptions::default().infer_coordinates(true),
    );
    assert!(module.is_err(), "the builder's `false`, set last");
    let mut b = SubcontextBuilder::under(parent.as_ref());
    b.infer_coordinates(false)
        .with_compile_options(CompileOptions::default().infer_coordinates(true))
        .body(BodyFragment::PolydatSource(PHASE.into()));
    let c = b
        .finalize()
        .expect("the options' `true`, set last")
        .instantiate_under(parent.as_ref(), engine, &[])
        .expect("instantiates");
    assert_eq!(
        c.input_names(),
        vec!["cycle".to_string(), "seed".to_string()]
    );
}

/// Under a parent that has coordinates, a coordinate of the parent is
/// the module's own coordinate of the name, and a name declared nowhere
/// is a coordinate beside it, in name order, as a program's are.
#[test]
fn the_option_under_a_parent_with_coordinates() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(PARENT, parent_engine);
            parent.put_coordinates(&[4]);
            // A computed output reaches the child through the cell the
            // parent writes when it computes it.
            assert_eq!(parent.pull("seed"), Value::U64(12), "{pair}");
            let mut c = inferring_child(parent.as_ref(), "y := cycle + seed + zzz\n", child_engine);
            assert_eq!(c.coord_count(), 2, "{pair}");
            assert_eq!(
                c.input_names()[..2],
                ["cycle".to_string(), "zzz".to_string()],
                "{pair}"
            );
            c.put_coordinates(&[4, 5]);
            assert_eq!(c.pull("y"), Value::U64(21), "{pair}");
        }
    }
}

/// A body that declares one `input` and reads another name nothing
/// declares infers that name too, as a program does whether or not it
/// declares others: `input a: u64` and `a + b` has the coordinates `a`
/// and `b`, those of the same program compiled on its own. Without the
/// option `b` is refused.
#[test]
fn the_option_with_a_body_that_declares_an_input_matches_a_program() {
    const BODY: &str = "input a: u64\nx := a + b + seed\n";
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(ROOT, parent_engine);
            parent
                .set_input("seed", Value::U64(9))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut c = inferring_child(parent.as_ref(), BODY, child_engine);
            let top = compile("input a: u64\nx := a + b\n", child_engine);
            assert_eq!(c.coord_count(), 2, "{pair}");
            assert_eq!(c.coord_count(), top.coord_count(), "{pair}");
            assert_eq!(
                c.input_names()[..2],
                top.input_names()[..],
                "{pair}: `a` then `b`"
            );
            c.put_coordinates(&[2, 3]);
            assert_eq!(c.pull("x"), Value::U64(14), "{pair}");
        }
        let parent = compile(ROOT, parent_engine);
        let text = refusal(build_inferring(
            parent.as_ref(),
            BODY,
            false,
            CompileOptions::default(),
        ));
        assert!(
            text.starts_with("compile error: `b` read by `x` at line 2, col 1 is declared neither"),
            "{parent_engine}: {text}"
        );
    }
}

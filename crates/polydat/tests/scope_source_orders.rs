// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A geometric or sampling order over a cartesian whose sources read
//! names the scope resolves (comprehension_forms.md §10.7.7). The build
//! evaluates each such source, keeps its expression, and gains the count
//! it evaluated to, so the cartesian is a lattice of known axes and
//! `extrema`, `shells`, `diagonal`, `antidiagonal`, `lhs` and `shuffle`
//! take it, as they did when 0.17.0 froze such a source into a literal.
//! The traversal evaluates the source again in the scope it opens in and
//! selects from the values it opens with, never from the build's count,
//! so an extern a host sets after the build is traversed as it then is.

use polydat::ast::Value;
use polydat::dsl::compile::CompileOptions;
use polydat::iteration::comprehension::flatten::flatten_static_sources;
use polydat::iteration::comprehension::runtime::RuntimeTuple;
use polydat::iteration::comprehension::spec::{ComprehensionSpec, ForSpec};
use polydat::iteration::comprehension::validate::Mode;
use polydat::iteration::comprehension::{
    Comprehension, Validated, evaluate_for_iteration, validate,
};
use polydat::kernel::PolydatKernel;
use polydat::kernel::interp::{Lookup, NoScope};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The orders that need a closed-form index of their input, each with
/// a count where the strategy takes one.
const ORDERS: &[&str] = &[
    "extrema",
    "extrema/1",
    "shells/2",
    "diagonal/3",
    "antidiagonal/3",
    "lhs/2",
    "shuffle/3",
];

/// The parent nmbrs builds a parameter sweep under: two externs a host
/// may set, and two constants over them.
const PARAMS: &str = r#"
extern a_v: str = "1, 2"
extern b_v: str = "x, y"
const a := a_v
const b := b_v
"#;

fn params() -> PolydatKernel {
    polydat::dsl::compile_interpreter(PARAMS, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("the parent compiles: {e}"))
}

/// The comprehension `for_text` ordered by `order`, as nmbrs builds it.
fn spec(for_text: &str, order: &str) -> Comprehension {
    ComprehensionSpec {
        r#for: ForSpec::Inline(for_text.into()),
        r#where: None,
        order: Some(order.into()),
    }
    .into_algebra()
    .unwrap_or_else(|e| panic!("`{for_text}` order {order}: {e}"))
}

/// The comprehension flattened against `scope` and validated, as a
/// `for` statement validates one before it dispenses.
fn validated(comp: &Comprehension, scope: &dyn Lookup) -> Validated {
    let flat = flatten_static_sources(comp, scope).unwrap_or_else(|e| panic!("{comp:?}: {e}"));
    validate(&flat, Mode::Permissive).unwrap_or_else(|e| panic!("for_each: {e}\n{comp:?}"))
}

/// The tuples of the literal program `for_text` ordered by `order`.
fn literal_tuples(for_text: &str, order: &str) -> Vec<RuntimeTuple> {
    let scope = NoScope::new();
    evaluate_for_iteration(&validated(&spec(for_text, order), &scope), &scope)
        .unwrap_or_else(|e| panic!("`{for_text}` order {order}: {e}"))
}

/// nmbrs's `extrema_orders_a_cartesian_of_param_sources`: a cartesian
/// whose clauses read externs the scope resolves validates under
/// `extrema/1`, as it did on 0.17.0, where 0.17.1 refused it with
/// ``V4: strategy `Extrema` cannot take this input: input has no
/// closed-form index function``. The sources are read by bare name and
/// by placeholder.
#[test]
fn nmbrs_extrema_over_a_cartesian_of_param_sources_validates() {
    let scope = params();
    for for_text in ["a in a_v, b in b_v", "a in {a_v}, b in {b_v}"] {
        let comp = spec(for_text, "extrema/1");
        let flat = flatten_static_sources(&comp, &scope).expect("the sources evaluate");
        let valid = validate(&flat, Mode::Permissive);
        assert!(valid.is_ok(), "`{for_text}`: {:?}", valid.err());
    }
}

/// Every closed-form order over such a cartesian validates, and its
/// traversal dispenses the tuples the literal program dispenses.
#[test]
fn every_closed_form_order_over_scope_sources_is_the_literal_programs() {
    let scope = params();
    for order in ORDERS {
        let want = literal_tuples(r#"a in [1, 2], b in ["x", "y"]"#, order);
        assert!(!want.is_empty(), "{order}");
        for for_text in ["a in a_v, b in b_v", "a in {a_v}, b in {b_v}"] {
            let valid = validated(&spec(for_text, order), &scope);
            let got = evaluate_for_iteration(&valid, &scope)
                .unwrap_or_else(|e| panic!("`{for_text}` order {order}: {e}"));
            assert_eq!(got, want, "`{for_text}` order {order}");
        }
    }
}

/// An extern the host sets after the comprehension was validated is
/// traversed with the value it then has: the build's count of two
/// values judged the shape, and the traversal selects from the three it
/// opens with, as the literal program of those three does.
#[test]
fn an_extern_set_after_validation_is_traversed_as_it_then_is() {
    for order in ORDERS {
        let mut scope = params();
        let valids: Vec<Validated> = ["a in a_v, b in b_v", "a in {a_v}, b in {b_v}"]
            .iter()
            .map(|t| validated(&spec(t, order), &scope))
            .collect();
        scope
            .set_input("a_v", Value::Str("1, 2, 3".into()))
            .expect("the extern takes a string");
        scope
            .set_input("b_v", Value::Str("x, y, z, w".into()))
            .expect("the extern takes a string");
        let want = literal_tuples(r#"a in [1, 2, 3], b in ["x", "y", "z", "w"]"#, order);
        if order.starts_with("extrema") {
            // The corners of the new lattice, which the old one lacks.
            assert!(
                want.iter().any(|t| t[0].1 == Value::U64(3)),
                "{order}: {want:?}"
            );
        }
        for valid in &valids {
            let got = evaluate_for_iteration(valid, &scope).expect("the traversal opens");
            assert_eq!(got, want, "{order}");
        }
    }
}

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

/// An activation's coordinates and the body's output `s`.
type Activated = (Vec<(String, Value)>, Value);

/// The coordinates and the body's output of every activation of the
/// program's one traversal on `engine`, `None` for a mode the engine
/// does not have.
fn activations(src: &str, engine: Engine) -> Option<Vec<Activated>> {
    let mut kernel = match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
        Ok(kernel) => kernel,
        Err(e) => {
            let message = e.to_string();
            assert!(
                message.contains(") engine refuses this program: "),
                "{engine}: {message}\n{src}"
            );
            return None;
        }
    };
    kernel.put_coordinates(&[0]);
    let stream = kernel
        .traverse(0)
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    let mut out = Vec::new();
    for index in 0..stream.len() {
        let mut act = stream
            .activation_on(index, engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let bindings = act.bindings.clone();
        act.for_each_cycle(|_, k| out.push((bindings.clone(), k.pull("s"))));
    }
    Some(out)
}

/// A `for` statement whose sources read constants the build knows, by
/// name, by placeholder and through a computed range and a generator,
/// takes every closed-form order, and dispenses, on every engine and in
/// every provenance mode, the activations of the program that writes
/// those sources as literals.
#[test]
fn a_for_over_known_constants_takes_every_closed_form_order_on_every_engine() {
    let program = |sources: &str, order: &str| {
        format!(
            "input cycle: u64\nconst a_v := \"1, 2, 3\"\nconst n := 4\nfor {sources} order {order} {{\n    \
             s := u64_add(a, u64_mul(b, 10))\n}}\n"
        )
    };
    for order in ORDERS {
        let literal = program("a in [1, 2, 3], b in [1, 1, 2, 3]", order);
        let want = activations(&literal, Engine::Interpreter(JitMode::Off)).expect("interpreter");
        assert!(!want.is_empty(), "{order}");
        for sources in [
            "a in a_v, b in fib(n)",
            "a in {a_v}, b in fib({n})",
            "a in 1..(n + 0), b in fib(n)",
        ] {
            let src = program(sources, order);
            for engine in every_mode() {
                if let Some(got) = activations(&src, engine) {
                    assert_eq!(got, want, "{engine}: {order}\n{src}");
                }
            }
        }
    }
}

/// The refusals of the build's evaluation hold: a source over a known
/// constant whose value fails is refused when the program is built, and
/// one over a host's scope whose value fails is refused by the flatten.
#[test]
fn a_failing_source_over_a_known_constant_is_still_refused_at_build() {
    let src = "input cycle: u64\nconst n := 18446744073709551615\nfor p in to_i64({n}), q in \
               1..3 order extrema/1 {\n    x := u64_add(cycle, 1)\n}\n";
    for engine in every_mode() {
        match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: the build accepts a source that fails"),
            Err(e) => {
                let message = e.to_string();
                assert!(
                    message.contains(") engine refuses this program: ")
                        || message.contains(
                            "'to_i64(18446744073709551615)' could not be computed at build"
                        ),
                    "{engine}: {message}"
                );
            }
        }
    }
    let scope = params();
    let failing = spec("a in to_i64({a_v}), b in b_v", "extrema/1");
    let err = flatten_static_sources(&failing, &scope)
        .expect_err("a source over the scope that fails is refused");
    assert!(
        err.to_string().starts_with("source 'a in to_i64({a_v})': "),
        "{err}"
    );
}

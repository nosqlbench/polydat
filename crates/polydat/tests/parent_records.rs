// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A scope module built under a parent reads a record of the parent as
//! the parent reads it (subcontext_construction.md §2.5,
//! polydat_grammar.md §4, type_system.md §8.5): a member in a binding, a
//! nested member, a member that is a list (indexed, sliced, a `fold`'s
//! source, zipped), a member in a `where` predicate and in a source's
//! bound, a member in a tile's hole and in a tile projection's body, and
//! the whole record where the language reads one (a module's record
//! parameter, a `fold`'s start, a copy); of a record the parent binds, a
//! `shared` record, a `const` record, a `stability_profile` result and a
//! product stream's kept lists. Each is compared with the same statements
//! evaluated in the parent and with the values computed here, for every
//! pair of engines and provenance modes, parent and child, and on every
//! path that builds a module under a parent; the module receives only the
//! members it reads. A module that declares the record's name keeps its
//! own; a grandchild reads the record through the middle scope; the
//! refusals name the program's text.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::kernel::subcontext::{
    BodyFragment, ChildName, PolydatMatter, SourceContext, SubcontextBuilder, wrap_root_kernel,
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
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

/// The modules the parent makes its records with.
const MODULES: &str = "mk(a: u64, b: u64) -> (lo: u64, hi: u64) := {
    lo := a
    hi := b
}
mk_inner(a: u64) -> (a: u64, b: u64) := {
    a := a
    b := a + 1
}
nest(inner: {a: u64, b: u64}) -> (inner: {a: u64, b: u64}, k: u64) := {
    inner := inner
    k := 1
}
lists(n: u64) -> (xs: vec_u64, k: u64) := {
    xs := [n, n + 1, n + 2]
    k := n
}
";

/// The modules a program that passes a record whole calls: written in
/// the parent and in the module alike, since a module built under a
/// parent calls the modules it defines itself.
const CALLED: &str = "step(r: {lo: u64, hi: u64}, x: u64) -> (v: u64) := {
    v := r.lo * 10 + r.hi + x
}
grow(acc: {lo: u64, hi: u64}, x: u64) -> (lo: u64, hi: u64) := {
    lo := acc.lo + x
    hi := acc.hi
}
madd(acc: u64, x: u64, z: u64) -> (v: u64) := {
    v := acc + x * z
}
";

/// The parent's records: one that moves with the cycle, a nested one, one
/// with a list member, a `shared` one, a `const` one, a
/// `stability_profile` result, and a product stream's kept lists.
const RECORDS: &str = "extern vals: vec_u64 = [1, 2, 3, 4, 5, 6, 7, 8]
b := mk(cycle, cycle + 4)
deep := nest(mk_inner(cycle % 5))
p := lists(cycle % 7)
shared home := mk(6, 9)
const fixed := mk(2, 3)
extern xsf: vec_f64 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
extern sc: vec_u64 = [6]
sp := stability_profile(xsf, sc, margin: 0.05, min_samples: 4)
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 8)
phases := fold(for s in samples, welford_step, welford_init(), map: s.rate, split: s.phase != prev.phase, keep: 4)
";

/// The parent every case is built under.
fn parent_source() -> String {
    format!("input cycle: u64\n{MODULES}{CALLED}{RECORDS}")
}

/// One form a module reads a record of its parent in: the statements,
/// which bind `o_<name>`, and the value at a cycle, where it is computed
/// here (`None` for one only the parent's evaluation answers).
struct Form {
    name: &'static str,
    statements: &'static str,
    want: fn(u64) -> Option<Value>,
}

fn u64s(v: &[u64]) -> Value {
    Value::VecU64(polydat::ast::SliceArc::from_vec(v.to_vec()))
}

/// `p.xs` at `cycle`.
fn xs(cycle: u64) -> [u64; 3] {
    let n = cycle % 7;
    [n, n + 1, n + 2]
}

const FORMS: &[Form] = &[
    Form {
        name: "member",
        statements: "o_member := b.lo + 1\n",
        want: |c| Some(Value::U64(c + 1)),
    },
    Form {
        name: "nested",
        statements: "o_nested := deep.inner.a + deep.inner.b * deep.k\n",
        want: |c| Some(Value::U64(c % 5 + (c % 5 + 1))),
    },
    Form {
        name: "list",
        statements: "o_list := p.xs\n",
        want: |c| Some(u64s(&xs(c))),
    },
    Form {
        name: "index",
        statements: "o_index := p.xs[1]\n",
        want: |c| Some(Value::U64(xs(c)[1])),
    },
    Form {
        name: "slice",
        statements: "o_slice := fold(for x in p.xs[1..], u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64(xs(c)[1] + xs(c)[2])),
    },
    Form {
        name: "source",
        statements: "o_source := fold(for x in p.xs, u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64(xs(c).iter().sum())),
    },
    Form {
        name: "zip",
        statements: "o_zip := fold(for (x, z) in (p.xs, p.xs), madd, 0)\n",
        want: |c| Some(Value::U64(xs(c).iter().map(|x| x * x).sum())),
    },
    Form {
        name: "predicate",
        statements: "o_predicate := fold(for x in vals where {x} > {b.lo}, u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64((1..=8).filter(|x| *x > c).sum())),
    },
    Form {
        name: "nested_predicate",
        statements: "o_nested_predicate := fold(for x in vals where {x} <= {deep.inner.b}, u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64((1..=8).filter(|x| *x <= c % 5 + 1).sum())),
    },
    Form {
        name: "bound",
        statements: "o_bound := fold(for k in 0..b.hi, u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64((0..c + 4).sum())),
    },
    Form {
        name: "bound_placeholder",
        statements: "o_bound_placeholder := fold(for k in 0..{b.hi}, u64_add(_, _), 0)\n",
        want: |c| Some(Value::U64((0..c + 4).sum())),
    },
    Form {
        name: "parameter",
        statements: "o_parameter := step(b, 1)\n",
        want: |c| Some(Value::U64(c * 10 + c + 4 + 1)),
    },
    Form {
        name: "copy",
        statements: "copied := b\no_copy := copied.hi - copied.lo\n",
        want: |_| Some(Value::U64(4)),
    },
    Form {
        name: "init",
        statements: "grown := fold(for x in p.xs, grow, b)\no_init := grown.lo * 100 + grown.hi\n",
        want: |c| Some(Value::U64((c + xs(c).iter().sum::<u64>()) * 100 + c + 4)),
    },
    Form {
        name: "shared",
        statements: "o_shared := home.lo * home.hi\n",
        want: |_| Some(Value::U64(54)),
    },
    Form {
        name: "const",
        statements: "o_const := fixed.lo + fixed.hi\n",
        want: |_| Some(Value::U64(5)),
    },
    Form {
        name: "tile",
        statements: "tile o_tile := { lo=${b.lo} @for x in p.xs { ${x + deep.inner.a} } }\n",
        want: |c| {
            let body: String = xs(c).iter().map(|x| (x + c % 5).to_string()).collect();
            Some(Value::Str(format!("{{ lo={c} {body} }}").into()))
        },
    },
    Form {
        name: "profile",
        statements: "o_profile := sp.stable\n",
        want: |_| None,
    },
    Form {
        name: "profile_index",
        statements: "o_profile_index := sp.n[0] + 1\n",
        want: |_| None,
    },
    Form {
        name: "profile_settled",
        statements: "o_profile_settled := sp.settled_value\n",
        want: |_| None,
    },
    Form {
        name: "kept",
        statements: "o_kept := phases.mean\n",
        want: |_| None,
    },
];

/// Every form's statements, in order.
fn forms_text() -> String {
    FORMS.iter().map(|f| f.statements).collect()
}

/// The module every form is read in: its own coordinate and the modules
/// it calls, then the forms.
fn module_source() -> String {
    format!("input cycle: u64\n{CALLED}{}", forms_text())
}

/// The cycles each case is read at.
const CYCLES: [u64; 4] = [0, 1, 3, 9];

/// A module of `source` built under `parent` through
/// [`SubcontextBuilder::under`], instantiated on `engine`.
fn child(parent: &dyn Kernel, source: &str, engine: Engine) -> Box<dyn Kernel> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("child"));
    b.body(BodyFragment::PolydatSource(source.to_string()));
    b.finalize()
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"))
        .instantiate_under(parent, engine, &[])
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"))
}

/// Position `parent` at `cycle` and compute every output, so each value
/// a module reads of it is written to the cell the module reads through.
fn advance(parent: &mut dyn Kernel, cycle: u64) {
    parent.put_coordinates(&[cycle]);
    for name in parent.output_names() {
        parent.pull(&name);
    }
}

/// What `kernel` answers for every form at `cycle`, the parent advanced
/// to it first.
fn answers(kernel: &mut dyn Kernel, parent: &mut dyn Kernel, cycle: u64) -> Vec<Value> {
    advance(parent, cycle);
    kernel.put_coordinates(&[cycle]);
    FORMS
        .iter()
        .map(|f| kernel.pull(&format!("o_{}", f.name)))
        .collect()
}

/// The forms evaluated in the parent itself on `engine`: what the module
/// must answer.
fn in_parent(engine: Engine) -> Box<dyn Kernel> {
    compile(&format!("{}{}", parent_source(), forms_text()), engine)
}

/// What the parent's own evaluation answers for every form at `cycle`.
fn reference_at(reference: &mut dyn Kernel, cycle: u64) -> Vec<Value> {
    reference.put_coordinates(&[cycle]);
    FORMS
        .iter()
        .map(|f| reference.pull(&format!("o_{}", f.name)))
        .collect()
}

/// Check `got`, a module's answers at `cycle`, against `reference`, the
/// parent's, and the values computed here; each wrong form is noted.
fn check(what: &str, cycle: u64, got: &[Value], reference: &[Value], wrong: &mut Vec<String>) {
    for ((form, got), reference) in FORMS.iter().zip(got).zip(reference) {
        let want = (form.want)(cycle);
        if got != reference || want.as_ref().is_some_and(|w| w != got) {
            wrong.push(format!(
                "{what} `{}` cycle {cycle}: got {got:?}, the parent {reference:?}, computed {want:?}",
                form.name
            ));
        }
    }
}

/// Every form, for every pair of engines and provenance modes, parent and
/// child: the module answers what the parent answers for the same
/// statements, and what is computed here.
#[test]
fn a_module_reads_a_parents_record_in_every_form_on_every_engine_pair() {
    let mut wrong = Vec::new();
    for parent_engine in engines() {
        let mut reference = in_parent(parent_engine);
        let mut parent = compile(&parent_source(), parent_engine);
        let module = {
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("child"));
            b.body(BodyFragment::PolydatSource(module_source()));
            b.finalize()
                .unwrap_or_else(|e| panic!("{parent_engine}: {e}"))
        };
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut c = module
                .instantiate_under(parent.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            for cycle in CYCLES {
                let want = reference_at(reference.as_mut(), cycle);
                let got = answers(c.as_mut(), parent.as_mut(), cycle);
                check(&pair, cycle, &got, &want, &mut wrong);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The module receives only the members it reads, each typed as the
/// parent has it: a record read whole is every member of it.
#[test]
fn only_the_members_a_module_reads_reach_it() {
    let parent = compile(&parent_source(), Engine::Interpreter(JitMode::Auto));
    let cases: [(&str, &[&str]); 5] = [
        ("y := b.lo + 1\n", &["b.lo"]),
        ("y := deep.inner.b\n", &["deep.inner.b"]),
        ("c := b\ny := c.lo\n", &["b.lo", "b.hi"]),
        ("y := fold(for x in p.xs, u64_add(_, _), 0)\n", &["p.xs"]),
        ("y := home.hi + fixed.lo\n", &["home.hi", "fixed.lo"]),
    ];
    for (source, members) in cases {
        let c = child(parent.as_ref(), source, Engine::Interpreter(JitMode::Auto));
        let mut inputs = c.input_names();
        inputs.sort();
        let mut want: Vec<String> = members.iter().map(|m| m.to_string()).collect();
        want.sort();
        assert_eq!(inputs, want, "{source}");
        for member in members {
            assert_eq!(
                c.input_port_type(member),
                parent.output_type(member),
                "{source}: `{member}`"
            );
        }
    }
}

/// Every path that builds a module under a parent reads the parent's
/// records alike, on every engine: the source builder and statements
/// through `SubcontextBuilder::under`, `PolydatMatter::build_under` from
/// source and from statements, an op template's result bindings, and a
/// typed root's builder with `spawn`.
#[test]
fn every_path_that_builds_under_a_parent_reads_its_records() {
    let mut wrong = Vec::new();
    for engine in engines() {
        let mut reference = in_parent(engine);
        let source = module_source();
        let statements = polydat::dsl::parse_polydat(&source)
            .expect("parses")
            .statements;
        let mut parent = compile(&parent_source(), engine);

        let mut kernels: Vec<(&str, Box<dyn Kernel>)> = Vec::new();
        kernels.push(("source", child(parent.as_ref(), &source, engine)));
        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.body(BodyFragment::Statements(statements.clone()));
        let module = b
            .finalize()
            .unwrap_or_else(|e| panic!("{engine}: statements: {e}"));
        kernels.push((
            "statements",
            module
                .instantiate_under(parent.as_ref(), engine, &[])
                .unwrap_or_else(|e| panic!("{engine}: statements: {e}")),
        ));
        for (what, matter) in [
            (
                "matter from source",
                PolydatMatter::builder().label("child").source(&source),
            ),
            (
                "matter from statements",
                PolydatMatter::builder()
                    .label("child")
                    .statements(statements.clone()),
            ),
        ] {
            let built = matter
                .build()
                .expect("matter")
                .build_under(parent.as_ref())
                .unwrap_or_else(|e| panic!("{engine}: {what}: {e}"));
            kernels.push((what, built));
        }
        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nextern ok: bool = true\n".into(),
        ));
        b.add_result_bindings(&format!("{CALLED}{}", forms_text()))
            .expect("result bindings parse");
        let module = b
            .finalize()
            .unwrap_or_else(|e| panic!("{engine}: result bindings: {e}"));
        kernels.push((
            "result bindings",
            module
                .instantiate_under(parent.as_ref(), engine, &[])
                .unwrap_or_else(|e| panic!("{engine}: result bindings: {e}")),
        ));
        for (what, kernel) in kernels.iter_mut() {
            for cycle in CYCLES {
                let want = reference_at(reference.as_mut(), cycle);
                let got = answers(kernel.as_mut(), parent.as_mut(), cycle);
                check(&format!("{engine}: {what}"), cycle, &got, &want, &mut wrong);
            }
        }

        let root = wrap_root_kernel(compile(&parent_source(), engine), "root");
        let mut b = root.subcontext_builder();
        b.body(BodyFragment::PolydatSource(source.clone()));
        let module = b
            .finalize()
            .unwrap_or_else(|e| panic!("{engine}: typed root: {e}"));
        let spawned = root
            .spawn(ChildName::from_segments(["child".to_string()]), module)
            .unwrap_or_else(|e| panic!("{engine}: spawn: {e}"));
        for cycle in CYCLES {
            let want = reference_at(reference.as_mut(), cycle);
            let got = {
                let mut parent = root.lock_inner();
                let mut kernel = spawned.lock_inner();
                answers(kernel.as_mut(), parent.as_mut(), cycle)
            };
            check(&format!("{engine}: spawn"), cycle, &got, &want, &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A `for` statement of the module reads a parent's record member in its
/// body and a member list as its source, as a `for` statement of the
/// parent does.
#[test]
fn a_for_statement_of_a_module_reads_a_parents_record() {
    let body = "for x in p.xs {\n    z := x * 10 + b.lo\n}\n";
    let read = |k: &mut dyn Kernel, engine: Engine, cycle: u64| -> Vec<Value> {
        let stream = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        (0..stream.len())
            .map(|i| {
                let mut act = stream
                    .activation_on(i, engine)
                    .unwrap_or_else(|e| panic!("{engine}: {e}"));
                act.cycle(cycle).pull("z")
            })
            .collect()
    };
    for parent_engine in engines() {
        let mut reference = compile(&format!("{}{body}", parent_source()), parent_engine);
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(&parent_source(), parent_engine);
            let mut c = child(
                parent.as_ref(),
                &format!("input cycle: u64\n{body}"),
                child_engine,
            );
            for cycle in CYCLES {
                advance(parent.as_mut(), cycle);
                c.put_coordinates(&[cycle]);
                reference.put_coordinates(&[cycle]);
                let want: Vec<Value> = xs(cycle)
                    .iter()
                    .map(|x| Value::U64(x * 10 + cycle))
                    .collect();
                assert_eq!(
                    read(c.as_mut(), child_engine, cycle),
                    want,
                    "{pair} cycle {cycle}"
                );
                assert_eq!(
                    read(reference.as_mut(), parent_engine, cycle),
                    want,
                    "{pair} cycle {cycle}: the parent"
                );
            }
        }
    }
}

/// A product stream's kept lists reach a module as the parent's lists,
/// as the stream's segments close.
#[test]
fn a_module_reads_a_product_streams_kept_lists() {
    let f64s = |v: &[f64]| Value::VecF64(polydat::ast::SliceArc::from_vec(v.to_vec()));
    let i64s = |v: &[i64]| Value::VecI64(polydat::ast::SliceArc::from_vec(v.to_vec()));
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = compile(&parent_source(), parent_engine);
            let mut c = child(
                parent.as_ref(),
                "means := phases.mean\nns := phases.n\n",
                child_engine,
            );
            parent
                .append_columns(
                    "samples",
                    &[
                        ("ts", i64s(&[0, 1, 2, 3])),
                        ("rate", f64s(&[1.0, 3.0, 10.0, 20.0])),
                        ("phase", u64s(&[0, 0, 1, 2])),
                    ],
                )
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let means = parent.pull("phases.mean");
            let ns = parent.pull("phases.n");
            assert_eq!(means, f64s(&[2.0, 10.0]), "{pair}: the parent");
            assert_eq!(c.pull("means"), means, "{pair}");
            assert_eq!(c.pull("ns"), ns, "{pair}");
        }
    }
}

/// A grandchild reads a record of its grandparent through the middle
/// scope, which has the members it reads itself.
#[test]
fn a_grandchild_reads_a_record_through_the_middle_scope() {
    for parent_engine in engines() {
        for child_engine in engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = compile(&parent_source(), parent_engine);
            let mut middle = child(
                root.as_ref(),
                "input cycle: u64\nm := b.lo + b.hi + deep.inner.a\n",
                child_engine,
            );
            let mut leaf = child(
                middle.as_ref(),
                &format!("input cycle: u64\n{CALLED}g := step(b, deep.inner.a) + m\n"),
                child_engine,
            );
            for cycle in CYCLES {
                advance(root.as_mut(), cycle);
                advance(middle.as_mut(), cycle);
                leaf.put_coordinates(&[cycle]);
                let (lo, hi, a) = (cycle, cycle + 4, cycle % 5);
                assert_eq!(
                    leaf.pull("g"),
                    Value::U64(lo * 10 + hi + a + (lo + hi + a)),
                    "{pair} cycle {cycle}"
                );
            }
        }
    }
}

/// A middle scope has a record of its parent by the members its own body
/// reads, so a grandchild that passes the record whole through a middle
/// scope that reads one member passes a record of that member alone.
#[test]
fn a_grandchild_reads_a_record_by_the_members_the_middle_scope_reads() {
    let engine = Engine::Interpreter(JitMode::Auto);
    let root = compile(&parent_source(), engine);
    let middle = child(root.as_ref(), "m := b.lo\n", engine);
    let text = refusal(middle.as_ref(), &format!("{CALLED}g := step(b, 0)\n"));
    assert_eq!(
        text,
        "compile error: line 11, col 11: module `step`: its parameter `r` is a record {lo: u64, hi: u64}, and `b` is a record {lo: u64}; a record parameter takes a record of its type"
    );
}

/// A module that declares the record's name keeps its own: a record of
/// its own, or one value.
#[test]
fn a_module_that_declares_the_name_keeps_its_own() {
    for engine in engines() {
        let mut parent = compile(&parent_source(), engine);
        advance(parent.as_mut(), 3);
        let mut own_record = child(
            parent.as_ref(),
            &format!("{MODULES}b := mk(100, 200)\ny := b.lo + b.hi\n"),
            engine,
        );
        assert_eq!(own_record.pull("y"), Value::U64(300), "{engine}");
        assert!(
            !own_record.input_names().iter().any(|n| n.starts_with("b.")),
            "{engine}: {:?}",
            own_record.input_names()
        );
        let mut own_value = child(parent.as_ref(), "b := 7\ny := b + 1\n", engine);
        assert_eq!(own_value.pull("y"), Value::U64(8), "{engine}");
    }
}

/// The refusal text of a module build.
fn refusal(parent: &dyn Kernel, source: &str) -> String {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("child"));
    b.body(BodyFragment::PolydatSource(source.to_string()));
    match b.finalize() {
        Ok(_) => panic!("built\n{source}"),
        Err(e) => e.to_string(),
    }
}

/// What a module may not read of a parent's record is refused at build,
/// naming the program's text: a member the record lacks, with the
/// members it has, at the end of a path or within it, in a binding and
/// in a source's placeholder; a member of a member that is one value; a
/// base that is a record in no scope; a name declared nowhere, with its
/// suggestion; a record read whole by a `for` body of the module; and a
/// fold over a product stream of the parent, whose kept lists it may name.
#[test]
fn what_a_module_cannot_read_of_a_parents_record_is_refused_naming_its_text() {
    let cases: [(&str, &str); 9] = [
        (
            "y := b.nosuch\n",
            "compile error: `b.nosuch` at line 1, col 6: `b` has members `lo`, `hi`, and no member `nosuch`",
        ),
        (
            "y := deep.inner.zz\n",
            "compile error: `deep.inner.zz` at line 1, col 6: `deep.inner` has members `a`, `b`, and no member `zz`",
        ),
        (
            "y := fold(for x in 0..{b.nosuch}, u64_add(_, _), 0)\n",
            "compile error: `fold(for x in 0..{b.nosuch}, …)` at line 1, col 6: source placeholder `{b.nosuch}`: `b` has members `lo`, `hi`, and no member `nosuch`",
        ),
        (
            "y := b.lo.x\n",
            "compile error: `b.lo.x` at line 1, col 6: `b.lo` is a u64, not a record, so it has no member `x`",
        ),
        (
            "y := zz.lo\n",
            "compile error: `zz.lo` at line 1, col 6: `zz` is neither a record nor a cursor in this scope, so it has no `lo`, and no scope around it declares a cursor `zz`",
        ),
        (
            "y := vasl\n",
            "compile error: `vasl` read by `y` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; did you mean `vals`?; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it",
        ),
        (
            "y := bb\n",
            "compile error: `bb` read by `y` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; did you mean `b`?; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it",
        ),
        (
            "for x in 0..2 {\n    y := b\n}\n",
            "compile error: `for x in 0..2` at line 1, col 1: `b` is a record of the scope around the body, with members `lo`, `hi`, and a body receives such a record by its members; read one of its members, such as `b.lo`",
        ),
        (
            "y := fold(for x in phases, f64_add(_, _), 0.0)\n",
            "compile error: line 1, col 6: `fold`: its source reads `phases`, a stream of the scope around this one; a fold over a stream carries across its appends only in the scope that declares it, and here it would fold the elements `phases` keeps, not its history; fold it there and read the result, or name the kept list (`kept := phases.n`) and fold that (carried_folds.md §5.4) (comprehension_forms.md §9.5.5)",
        ),
    ];
    let mut wrong = Vec::new();
    for engine in engines() {
        let parent = compile(&parent_source(), engine);
        for (source, want) in cases {
            let got = refusal(parent.as_ref(), source);
            if got != want {
                wrong.push(format!("{engine}: {source}\n  got:  {got}\n  want: {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A placeholder inside a comprehension's source expression reads exactly
//! as the bare name does (comprehension_forms.md §3.1.5), and the names
//! beside it are read as they are without it: in every position a
//! placeholder can stand in a source (the whole source, a call's
//! argument, a slice's bound, a range's bound, a generator's argument, a
//! list's element, inside arithmetic, a record's member, a composed
//! name), for every kind of name (a per-cycle wire, an extern, a
//! coordinate input, a `const`, a parent's name in a scope module, a
//! `for` body's element, a module's parameter, a record's member), in
//! every form that evaluates a source (a `fold`, a producer, a `for`
//! statement, a tile's `@for`), on every engine and in every provenance
//! mode. Each form is compared with the same source written with bare
//! names and with the values computed here; a name a source reads that
//! nothing binds is refused at build, beside a placeholder as alone.

use polydat::ast::Value;
use polydat::dsl::compile::CompileOptions;
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// Every engine in every provenance mode the build has.
fn every_mode() -> Vec<Engine> {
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
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// `src` built on `engine`: `Ok(None)` for a mode the engine does not
/// have, the build's refusal as `Err`.
fn build(src: &str, engine: Engine) -> Result<Option<Box<dyn Kernel>>, String> {
    match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
        Ok(k) => Ok(Some(k)),
        Err(KernelError::Refused { .. }) if !matches!(engine, Engine::Interpreter(_)) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// The list every source slices.
const XS: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

/// The list `t_<k>` holds, which a composed name `{t_{n}}` reads.
fn t(k: u64) -> Vec<f64> {
    vec![k as f64 * 10.0, k as f64 * 10.0 + 1.0]
}

/// The first `n` Fibonacci numbers.
fn fib(n: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut a, mut b) = (1u64, 1u64);
    for _ in 0..n {
        out.push(a);
        (a, b) = (b, a + b);
    }
    out
}

/// The values the names of a kind hold at one cycle.
#[derive(Clone, Copy, Debug)]
struct Names {
    n: u64,
    lo: u64,
    hi: u64,
}

/// A value the names move through from cycle to cycle.
fn moving(cycle: u64) -> Names {
    let lo = cycle % 2;
    Names {
        n: cycle % 3 + 1,
        lo,
        hi: lo + 2,
    }
}

/// The values the names of a kind that does not move hold.
const FIXED: Names = Names { n: 2, lo: 1, hi: 3 };

/// One position a placeholder stands in: the source written with `$n`,
/// `$lo` and `$hi` where a name stands, and the values it yields.
struct Position {
    what: &'static str,
    text: &'static str,
    /// Whether the elements are floats; integers otherwise.
    floats: bool,
    /// Whether the position has a bare form; a composed name has none.
    bare: bool,
    values: fn(Names) -> Vec<Value>,
}

fn u64s(values: impl IntoIterator<Item = u64>) -> Vec<Value> {
    values.into_iter().map(Value::U64).collect()
}

fn f64s(values: impl IntoIterator<Item = f64>) -> Vec<Value> {
    values.into_iter().map(Value::F64).collect()
}

/// Every position, each over the names of one kind.
const POSITIONS: &[Position] = &[
    Position {
        what: "the whole source",
        text: "$n",
        floats: false,
        bare: true,
        values: |v| u64s([v.n]),
    },
    Position {
        what: "a call's argument",
        text: "vec_tail(xs, $n)",
        floats: true,
        bare: true,
        values: |v| f64s(XS[5 - v.n as usize..].iter().copied()),
    },
    Position {
        what: "a slice's bounds",
        text: "xs[$lo..$hi]",
        floats: true,
        bare: true,
        values: |v| f64s(XS[v.lo as usize..v.hi as usize].iter().copied()),
    },
    Position {
        what: "a range's bound",
        text: "0..$n",
        floats: false,
        bare: true,
        values: |v| u64s(0..v.n),
    },
    Position {
        what: "a range's bound in arithmetic",
        text: "$lo..($hi + 1)",
        floats: false,
        bare: true,
        values: |v| u64s(v.lo..v.hi + 1),
    },
    Position {
        what: "a generator's argument",
        text: "fib($n)",
        floats: false,
        bare: true,
        values: |v| u64s(fib(v.n)),
    },
    Position {
        what: "a list's elements",
        text: "[$n, $hi]",
        floats: false,
        bare: true,
        values: |v| u64s([v.n, v.hi]),
    },
    Position {
        what: "a list element's arithmetic",
        text: "[$n + 1, $lo]",
        floats: false,
        bare: true,
        values: |v| u64s([v.n + 1, v.lo]),
    },
    Position {
        what: "a call argument's arithmetic",
        text: "vec_tail(xs, $n + 1)",
        floats: true,
        bare: true,
        values: |v| f64s(XS[4 - v.n as usize..].iter().copied()),
    },
    Position {
        what: "a slice beside a call",
        text: "vec_tail(xs[$lo..], $n)",
        floats: true,
        bare: true,
        values: |v| {
            let s = &XS[v.lo as usize..];
            f64s(s[s.len().saturating_sub(v.n as usize)..].iter().copied())
        },
    },
    Position {
        what: "a composed name",
        text: "{t_{$n}}",
        floats: true,
        bare: false,
        values: |v| f64s(t(v.n)),
    },
];

/// A kind of name: how a program declares `n`, `lo` and `hi`, and how
/// a placeholder and a bare name spell each.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Wire,
    Extern,
    Input,
    Const,
    Parent,
    Element,
    Param,
    Record,
}

const KINDS: [Kind; 8] = [
    Kind::Wire,
    Kind::Extern,
    Kind::Input,
    Kind::Const,
    Kind::Parent,
    Kind::Element,
    Kind::Param,
    Kind::Record,
];

impl Kind {
    /// What the names hold at `cycle`.
    fn names(self, cycle: u64) -> Names {
        match self {
            Kind::Wire | Kind::Input | Kind::Param | Kind::Record => moving(cycle),
            Kind::Extern | Kind::Const | Kind::Parent | Kind::Element => FIXED,
        }
    }

    /// `name` as the kind reads it.
    fn spell(self, name: &str) -> String {
        match self {
            Kind::Record => format!("rec.{name}"),
            _ => name.to_string(),
        }
    }

    /// `position`'s text, with a placeholder for each name when
    /// `placeholders`, the bare name otherwise.
    fn source(self, position: &Position, placeholders: bool) -> String {
        let mut text = position.text.to_string();
        for name in ["$n", "$lo", "$hi"] {
            let spelt = self.spell(&name[1..]);
            let written = if text.contains(&format!("{{{name}}}")) {
                // Inside a composition the leaf is a placeholder already.
                text = text.replace(&format!("{{{name}}}"), &format!("{{{spelt}}}"));
                continue;
            } else if placeholders {
                format!("{{{spelt}}}")
            } else {
                spelt
            };
            text = text.replace(name, &written);
        }
        text
    }

    /// Whether a position applies: a record's member composes no name.
    fn applies(self, position: &Position) -> bool {
        !(self == Kind::Record && !position.bare)
    }
}

/// Where the values of a form are read.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    Fold,
    Producer,
    For,
    Tile,
}

const FORMS: [Form; 4] = [Form::Fold, Form::Producer, Form::For, Form::Tile];

impl Kind {
    /// Whether the kind holds a form: a `for` body and a module hold no
    /// `for` statement here, and a module no tile, since the value is
    /// read from the scope a statement opens in.
    fn holds(self, form: Form) -> bool {
        match self {
            Kind::Element => matches!(form, Form::Fold | Form::Producer | Form::Tile),
            Kind::Param => matches!(form, Form::Fold | Form::Producer),
            _ => true,
        }
    }
}

/// The statements of `form` over `source`, its output `o<i>`.
fn statements(form: Form, i: usize, source: &str, floats: bool) -> String {
    let (step, zero) = if floats {
        ("f64_add(_, _)", "0.0")
    } else {
        ("u64_add(_, _)", "0")
    };
    match form {
        Form::Fold => format!("o{i} := fold(for x in {source}, {step}, {zero})\n"),
        Form::Producer => {
            format!("p{i} := for x in {source}\no{i} := fold(p{i}, {step}, {zero})\n")
        }
        Form::For => format!("for x in {source} {{\n    o{i} := x\n}}\n"),
        Form::Tile => format!("tile o{i} := \"@for x in {source} sep ',' {{${{x}}}}\"\n"),
    }
}

/// The declarations of `xs` and `t_1` through `t_3`.
fn lists() -> String {
    let mut out = "extern xs: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n".to_string();
    for k in 1..=3 {
        let [a, b] = t(k)[..] else { unreachable!() };
        out.push_str(&format!("extern t_{k}: vec_f64 = [{a:?}, {b:?}]\n"));
    }
    out
}

/// One case of a program: a position, written with placeholders or with
/// bare names, and the output it is read from.
#[derive(Clone)]
struct Case {
    position: usize,
    placeholders: bool,
    output: String,
}

/// Every case of `kind`: each position it applies to, with placeholders
/// and, where it has one, with bare names.
fn cases(kind: Kind) -> Vec<Case> {
    let mut out = Vec::new();
    for (p, position) in POSITIONS.iter().enumerate() {
        if !kind.applies(position) {
            continue;
        }
        for placeholders in [true, false] {
            if placeholders || position.bare {
                out.push(Case {
                    position: p,
                    placeholders,
                    output: String::new(),
                });
            }
        }
    }
    out
}

/// The program of `kind` that evaluates `cases` in `form`, each case's
/// output named; for a scope module, the parent's program and the
/// module's.
fn program(kind: Kind, form: Form, cases: &[Case]) -> (Option<String>, String, Vec<Case>) {
    let mut body = String::new();
    let mut cases = cases.to_vec();
    for (i, case) in cases.iter_mut().enumerate() {
        let position = &POSITIONS[case.position];
        let source = kind.source(position, case.placeholders);
        body.push_str(&statements(form, i, &source, position.floats));
        case.output = format!("o{i}");
    }
    let indent = |text: &str| {
        text.lines()
            .map(|l| format!("    {l}\n"))
            .collect::<String>()
    };
    let (parent, src) = match kind {
        Kind::Wire => (
            None,
            format!(
                "input cycle: u64\n{}n := cycle % 3 + 1\nlo := cycle % 2\nhi := lo + 2\n{body}",
                lists()
            ),
        ),
        Kind::Extern => (
            None,
            format!(
                "input cycle: u64\n{}extern n: u64 = 2\nextern lo: u64 = 1\nextern hi: u64 = 3\n{body}",
                lists()
            ),
        ),
        Kind::Input => (
            None,
            format!(
                "input cycle: u64\ninput n: u64\ninput lo: u64\ninput hi: u64\n{}{body}",
                lists()
            ),
        ),
        Kind::Const => (
            None,
            format!(
                "input cycle: u64\n{}const n := 2\nconst lo := 1\nconst hi := 3\n{body}",
                lists()
            ),
        ),
        Kind::Parent => (
            Some(format!(
                "input cycle: u64\n{}extern n: u64 = 2\nconst lo := 1\nextern hi: u64 = 3\n",
                lists()
            )),
            body,
        ),
        Kind::Element => (
            None,
            format!(
                "input cycle: u64\n{}for n in [2], lo in [1], hi in [3] {{\n{}}}\n",
                lists(),
                indent(&body)
            ),
        ),
        Kind::Param => {
            let outputs = cases
                .iter()
                .map(|c| {
                    let ty = if POSITIONS[c.position].floats {
                        "f64"
                    } else {
                        "u64"
                    };
                    format!("{}: {ty}", c.output)
                })
                .collect::<Vec<_>>()
                .join(", ");
            let src = format!(
                "input cycle: u64\n{}m(xs: vec_f64, t_1: vec_f64, t_2: vec_f64, t_3: vec_f64, n: u64, lo: u64, hi: u64) -> ({outputs}) := {{\n{}}}\nr := m(xs, t_1, t_2, t_3, cycle % 3 + 1, cycle % 2, cycle % 2 + 2)\n",
                lists(),
                indent(&body)
            );
            for case in &mut cases {
                case.output = format!("r.{}", case.output);
            }
            (None, src)
        }
        Kind::Record => (
            None,
            format!(
                "input cycle: u64\n{}trip(n: u64, lo: u64) -> (n: u64, lo: u64, hi: u64) := {{\n    n := n\n    lo := lo\n    hi := lo + 2\n}}\nrec := trip(cycle % 3 + 1, cycle % 2)\n{body}",
                lists()
            ),
        ),
    };
    (parent, src, cases)
}

/// What a case answers, in the shape its form answers it: a fold's sum,
/// and the values of a `for` statement's activations or a tile's
/// rendering, each written and joined by commas.
fn expected(form: Form, position: &Position, names: Names) -> Value {
    let values = (position.values)(names);
    match form {
        Form::Fold | Form::Producer if position.floats => Value::F64(
            values
                .iter()
                .map(|v| match v {
                    Value::F64(x) => *x,
                    other => panic!("not a float: {other:?}"),
                })
                .sum(),
        ),
        Form::Fold | Form::Producer => Value::U64(
            values
                .iter()
                .map(|v| match v {
                    Value::U64(x) => *x,
                    other => panic!("not an integer: {other:?}"),
                })
                .sum(),
        ),
        Form::For | Form::Tile => Value::Str(
            values
                .iter()
                .map(Value::to_display_string)
                .collect::<Vec<_>>()
                .join(",")
                .into(),
        ),
    }
}

/// A kernel a case is read from, with the parent it is built under, kept
/// alive beside it, where it has one.
type Built = (Box<dyn Kernel>, Option<Box<dyn Kernel>>);

/// The kernels a case is read from: the program, or the scope module
/// built under its parent with the parent beside it. `Ok(None)` for a
/// mode the engine does not have, the build's refusal as `Err`.
fn kernel(parent: Option<&str>, src: &str, engine: Engine) -> Result<Option<Built>, String> {
    match parent {
        None => Ok(build(src, engine)?.map(|k| (k, None))),
        Some(parent_src) => {
            let Some(parent) =
                build(parent_src, engine).unwrap_or_else(|e| panic!("{engine}: the parent: {e}"))
            else {
                return Ok(None);
            };
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("child"));
            b.body(BodyFragment::PolydatSource(src.to_string()));
            let child = b
                .finalize()
                .map_err(|e| e.to_string())?
                .instantiate_under(parent.as_ref(), engine, &[])
                .map_err(|e| e.to_string())?;
            Ok(Some((child, Some(parent))))
        }
    }
}

/// What `output` answers in `k` at `cycle`, in the shape `form` answers
/// it: a fold's value, the activations of a `for` statement's traversal
/// `index` written and joined, or a tile's text. A `for` body's names
/// are read in the one activation of its traversal.
fn read(
    k: &mut dyn Kernel,
    kind: Kind,
    form: Form,
    index: usize,
    output: &str,
    cycle: u64,
    engine: Engine,
) -> Value {
    // A scope module here reads its parent's names alone, and has no
    // coordinate of its own.
    match kind {
        Kind::Input => {
            let v = moving(cycle);
            k.put_coordinates(&[cycle, v.n, v.lo, v.hi]);
        }
        Kind::Parent => {}
        _ => k.put_coordinates(&[cycle]),
    }
    let text = |v: Value| Value::Str(v.to_display_string().into());
    if kind == Kind::Element {
        let stream = k
            .traverse(0)
            .unwrap_or_else(|e| panic!("{engine}: traversal: {e}"));
        let mut act = stream
            .activation_on(0, engine)
            .unwrap_or_else(|e| panic!("{engine}: activation: {e}"));
        let v = act.cycle(cycle).pull(output);
        return if form == Form::Tile { text(v) } else { v };
    }
    match form {
        Form::For => {
            let stream = k
                .traverse(index)
                .unwrap_or_else(|e| panic!("{engine}: traversal {index}: {e}"));
            let values: Vec<String> = (0..stream.len())
                .map(|i| {
                    let mut act = stream
                        .activation_on(i, engine)
                        .unwrap_or_else(|e| panic!("{engine}: activation {i}: {e}"));
                    act.cycle(cycle).pull(output).to_display_string()
                })
                .collect();
            Value::Str(values.join(",").into())
        }
        Form::Tile => text(k.pull(output)),
        Form::Fold | Form::Producer => k.pull(output),
    }
}

/// The cell a case is: its kind, form, position and source as written.
fn cell(kind: Kind, form: Form, case: &Case) -> String {
    let position = &POSITIONS[case.position];
    format!(
        "{kind:?} {form:?} {} ({}), `{}`",
        position.what,
        if case.placeholders {
            "placeholder"
        } else {
            "bare"
        },
        kind.source(position, case.placeholders)
    )
}

/// Every position over every kind of name, in every form, on every
/// engine and in every provenance mode: each builds, and each answers,
/// at every cycle, what is computed here, with placeholders as with bare
/// names. The cells that differ, or that the build refuses, are listed
/// together, each once.
#[test]
fn a_placeholder_in_a_source_reads_as_the_bare_name_does() {
    let mut wrong: Vec<String> = Vec::new();
    let mut note = |cell: String, what: String| {
        if !wrong.iter().any(|w| w.starts_with(&format!("{cell}:"))) {
            wrong.push(format!("{cell}: {what}"));
        }
    };
    for kind in KINDS {
        for form in FORMS {
            if !kind.holds(form) {
                continue;
            }
            let all = cases(kind);
            for engine in every_mode() {
                // The cases as one program; where its build is refused,
                // each case alone, so a refusal names its case.
                let (parent, src, named) = program(kind, form, &all);
                let mut runs: Vec<(Built, Vec<Case>)> = Vec::new();
                match kernel(parent.as_deref(), &src, engine) {
                    Ok(Some(built)) => runs.push((built, named)),
                    Ok(None) => continue,
                    Err(_) => {
                        for case in &all {
                            let (parent, src, named) =
                                program(kind, form, std::slice::from_ref(case));
                            match kernel(parent.as_deref(), &src, engine) {
                                Ok(Some(built)) => runs.push((built, named)),
                                Ok(None) => {}
                                Err(e) => note(
                                    cell(kind, form, case),
                                    format!("{engine}: the build refuses it: {e}"),
                                ),
                            }
                        }
                    }
                }
                for ((mut k, _parent), named) in runs {
                    for cycle in 0..4u64 {
                        for (index, case) in named.iter().enumerate() {
                            let position = &POSITIONS[case.position];
                            let want = expected(form, position, kind.names(cycle));
                            let got =
                                read(k.as_mut(), kind, form, index, &case.output, cycle, engine);
                            if got != want {
                                note(
                                    cell(kind, form, case),
                                    format!("{engine} cycle {cycle}: got {got:?}, want {want:?}"),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} cells differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A name a source reads beside a placeholder that nothing binds is
/// refused at build, on every engine, as the same name alone is, in a
/// `fold`, a producer, a `for` statement and a tile's `@for`, and in a
/// scope module built under a parent that does not have it.
#[test]
fn a_name_beside_a_placeholder_that_nothing_binds_is_refused_at_build() {
    let head = "input cycle: u64\nextern xs: vec_f64 = [1.0, 2.0]\nextern n: u64 = 2\n";
    let v3 = "V3: `xz` read by clause 'x' in `vec_tail(xz, {n})` is bound neither by the \
              comprehension nor by the scope it is evaluated in; did you mean `x`?";
    let cases = [
        (
            "s := fold(for x in vec_tail(xz, {n}), f64_add(_, _), 0.0)\n",
            format!("`fold(for x in vec_tail(xz, {{n}}), …)` at line 4, col 6: {v3}"),
        ),
        (
            "ps := for x in vec_tail(xz, {n})\ns := fold(ps, f64_add(_, _), 0.0)\n",
            format!("`fold(for ps, …)` at line 5, col 6: {v3}"),
        ),
        (
            "for x in vec_tail(xz, {n}) {\n    y := x\n}\n",
            format!("`for x in vec_tail(xz, {{n}})` at line 4, col 1: {v3}"),
        ),
        (
            "tile t := \"@for x in vec_tail(xz, {n}) {${x}}\"\n",
            format!("tile 't': projection: `for x in vec_tail(xz, {{n}})` at line 4, col 1: {v3}"),
        ),
    ];
    for engine in every_mode() {
        for (body, refusal) in &cases {
            let src = format!("{head}{body}");
            match build(&src, engine) {
                Err(e) => assert_eq!(e, *refusal, "{engine}\n{src}"),
                Ok(Some(_)) => panic!("{engine}: built\n{src}"),
                Ok(None) => {}
            }
        }
        // A scope module reads its parent's names; one the parent does
        // not have either is refused there too.
        let Some(parent) = build(head, engine).unwrap_or_else(|e| panic!("{engine}: {e}")) else {
            continue;
        };
        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.context(SourceContext::new("child"));
        b.body(BodyFragment::PolydatSource(
            "s := fold(for x in vec_tail(xz, {n}), f64_add(_, _), 0.0)\n".into(),
        ));
        let refusal = match b.finalize() {
            Ok(module) => match module.instantiate_under(parent.as_ref(), engine, &[]) {
                Ok(_) => panic!("{engine}: the module built"),
                Err(e) => e.to_string(),
            },
            Err(e) => e.to_string(),
        };
        assert_eq!(
            refusal,
            format!(
                "compile error: `fold(for x in vec_tail(xz, {{n}}), …)` at line 1, col 6: {v3}"
            ),
            "{engine}"
        );
    }
}

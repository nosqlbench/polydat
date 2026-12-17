// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A record member's placeholder in a `where` predicate (`{rec.n}`,
//! comprehension_forms.md §3.1.5, §10.9.1) reads the member's wire, as
//! the bare path does in a binding and the placeholder does in a source:
//! as a comparison's operand, inside a call, inside arithmetic, in a
//! membership test, under `&&`, and through a nested member
//! (`{deep.inner.a}`); over a record of the program, a record of the
//! parent a scope module is built under, a module's record parameter and
//! a `for` body's outer record; in a `fold`, a producer, a
//! `for` statement and a derivation with chained `where`s; on every
//! engine and in every provenance mode. Each is compared with the values
//! computed here and, where the scope has the member's wire by name,
//! with the same predicate written with the wire (`{rec__n}`). A tile's
//! `@for` predicate sees only its elements, and refuses a member's
//! placeholder as it refuses the wire's; a scope module refuses a
//! member its parent's record lacks in a predicate as it refuses it in a
//! binding; a base that is no record and a member the record lacks are
//! refused at build, naming what the base is and the record's members.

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

/// The list every comprehension draws from.
const VALS: [u64; 5] = [1, 2, 3, 4, 5];

/// The members a predicate reads at one cycle: `b.lo`, `b.hi` and
/// `deep.inner.a`.
#[derive(Clone, Copy, Debug)]
struct Members {
    lo: u64,
    hi: u64,
    a: u64,
}

/// Members that move from cycle to cycle.
fn moving(cycle: u64) -> Members {
    let lo = cycle % 3;
    Members {
        lo,
        hi: lo + 2,
        a: cycle % 4,
    }
}

/// One position a member's placeholder stands in: the predicate written
/// with `$lo`, `$hi` and `$a` where a member stands, and the elements of
/// `VALS` it keeps.
struct Position {
    what: &'static str,
    text: &'static str,
    keeps: fn(u64, Members) -> bool,
}

const POSITIONS: &[Position] = &[
    Position {
        what: "a comparison's operand",
        text: "{x} > $lo",
        keeps: |x, m| x > m.lo,
    },
    Position {
        what: "a call's argument",
        text: "to_f64({x}) > to_f64($lo) + 0.5",
        keeps: |x, m| x as f64 > m.lo as f64 + 0.5,
    },
    Position {
        what: "arithmetic",
        text: "{x} * $hi > 6",
        keeps: |x, m| x * m.hi > 6,
    },
    Position {
        what: "a nested member",
        text: "{x} > $a",
        keeps: |x, m| x > m.a,
    },
    Position {
        what: "a membership test",
        text: "{x} in [$lo, $hi, 5]",
        keeps: |x, m| x == m.lo || x == m.hi || x == 5,
    },
    Position {
        what: "a conjunction of two members",
        text: "{x} >= $lo && {x} - $lo < $hi",
        keeps: |x, m| x >= m.lo && x - m.lo < m.hi,
    },
];

/// `text` with each member written as its placeholder of the path
/// (`{b.lo}`) when `dotted`, of the member's wire (`{b__lo}`) otherwise.
fn spelt(text: &str, dotted: bool) -> String {
    let join = if dotted { "." } else { "__" };
    text.replace("$lo", &format!("{{b{join}lo}}"))
        .replace("$hi", &format!("{{b{join}hi}}"))
        .replace("$a", &format!("{{deep{join}inner{join}a}}"))
}

/// Where a predicate's comprehension is evaluated.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    Fold,
    Producer,
    For,
    Derivation,
}

const FORMS: [Form; 4] = [Form::Fold, Form::Producer, Form::For, Form::Derivation];

/// The statements of `form` over `predicate`, its output `o<i>`.
fn statements(form: Form, i: usize, predicate: &str) -> String {
    match form {
        Form::Fold => format!("o{i} := fold(for x in vals where {predicate}, u64_add(_, _), 0)\n"),
        Form::Producer => format!(
            "p{i} := for x in vals where {predicate}\no{i} := fold(p{i}, u64_add(_, _), 0)\n"
        ),
        Form::For => format!("for x in vals where {predicate} {{\n    o{i} := x\n}}\n"),
        Form::Derivation => format!(
            "q{i} := for x in vals where {{x}} > 0\n\
             d{i} := for q{i} where {predicate} where {{x}} != 9\n\
             o{i} := fold(d{i}, u64_add(_, _), 0)\n"
        ),
    }
}

/// Where the record a predicate reads is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// A record of the program.
    Top,
    /// A record of the parent a scope module is built under, which the
    /// module reads as the parent does.
    Parent,
    /// A module's record parameter.
    Param,
    /// The record of the scope a `for` body opens in.
    Body,
}

/// The kinds whose members a predicate reads.
const KINDS: [Kind; 4] = [Kind::Top, Kind::Parent, Kind::Param, Kind::Body];

impl Kind {
    /// The spellings of a member a predicate of the kind reads: the
    /// path, and the member's wire where the scope has the wire by that
    /// name; a module's parameter is the record the caller passed, whose
    /// members are wires of no name in the module.
    fn spellings(self) -> &'static [bool] {
        match self {
            Kind::Param => &[true],
            _ => &[true, false],
        }
    }

    /// Whether the kind holds a form: a module and a `for` body hold no
    /// `for` statement here, since its values are read from the scope it
    /// opens in.
    fn holds(self, form: Form) -> bool {
        match self {
            Kind::Param | Kind::Body => form != Form::For,
            _ => true,
        }
    }
}

/// The module definitions every program has: `mk` makes `b`, and
/// `nest` of `mk_inner` makes `deep`, whose `deep.inner.a` is nested.
const MODULES: &str = "mk(lo: u64, hi: u64) -> (lo: u64, hi: u64) := {\n    lo := lo\n    hi := hi\n}\n\
     mk_inner(a: u64) -> (a: u64, b: u64) := {\n    a := a\n    b := a + 1\n}\n\
     nest(inner: {a: u64, b: u64}) -> (inner: {a: u64, b: u64}, k: u64) := {\n    inner := inner\n    k := 1\n}\n";

/// The records that move with the cycle.
const MOVING: &str = "b := mk(cycle % 3, cycle % 3 + 2)\ndeep := nest(mk_inner(cycle % 4))\n";

/// The predicate of each case: a position, with the member's path or its
/// wire.
#[derive(Clone)]
struct Case {
    position: usize,
    dotted: bool,
    output: String,
}

/// Every position, in each spelling of `kind`.
fn cases(kind: Kind) -> Vec<Case> {
    (0..POSITIONS.len())
        .flat_map(|position| {
            kind.spellings().iter().map(move |&dotted| Case {
                position,
                dotted,
                output: String::new(),
            })
        })
        .collect()
}

/// The program of `kind` that evaluates `cases` in `form`, each case's
/// output named; for a scope module, the parent's program and the
/// module's.
fn program(kind: Kind, form: Form, cases: &[Case]) -> (Option<String>, String, Vec<Case>) {
    let mut body = String::new();
    let mut cases = cases.to_vec();
    for (i, case) in cases.iter_mut().enumerate() {
        let predicate = spelt(POSITIONS[case.position].text, case.dotted);
        body.push_str(&statements(form, i, &predicate));
        case.output = format!("o{i}");
    }
    let indent = |text: &str| {
        text.lines()
            .map(|l| format!("    {l}\n"))
            .collect::<String>()
    };
    let head = "input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n";
    match kind {
        Kind::Top => (None, format!("{head}{MODULES}{MOVING}{body}"), cases),
        // The module has a coordinate of its own, which the parent's
        // cycle positions.
        Kind::Parent => (
            Some(format!("{head}{MODULES}{MOVING}")),
            format!("input cycle: u64\n{body}"),
            cases,
        ),
        Kind::Param => {
            let outputs = cases
                .iter()
                .map(|c| format!("{}: u64", c.output))
                .collect::<Vec<_>>()
                .join(", ");
            let src = format!(
                "{head}{MODULES}m(vals: vec_u64, b: {{lo: u64, hi: u64}}, deep: {{inner: {{a: u64, b: u64}}, k: u64}}) -> ({outputs}) := {{\n{}}}\n\
                 r := m(vals, mk(cycle % 3, cycle % 3 + 2), nest(mk_inner(cycle % 4)))\n",
                indent(&body)
            );
            // A module of one output answers it as its value.
            let one = cases.len() == 1;
            for case in &mut cases {
                case.output = if one {
                    "r".to_string()
                } else {
                    format!("r.{}", case.output)
                };
            }
            (None, src, cases)
        }
        Kind::Body => (
            None,
            format!(
                "{head}{MODULES}{MOVING}for j in 0..1 {{\n{}}}\n",
                indent(&body)
            ),
            cases,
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

/// What a case answers: a fold's sum of the kept elements, or the kept
/// elements a `for` statement's activations take, written and joined.
fn expected(form: Form, position: &Position, members: Members) -> Value {
    let kept: Vec<u64> = VALS
        .iter()
        .copied()
        .filter(|x| (position.keeps)(*x, members))
        .collect();
    match form {
        Form::For => Value::Str(
            kept.iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
                .into(),
        ),
        _ => Value::U64(kept.iter().sum()),
    }
}

/// What `output` answers in `k` at `cycle`: a fold's value, or the
/// activations of the `for` statement's traversal `index`, written and
/// joined. A `for` body's outputs are read in its one activation. A
/// scope module's parent computes the members at `cycle` first, which
/// reach the module through the cells the parent writes as it computes
/// them.
#[allow(clippy::too_many_arguments)]
fn read(
    k: &mut dyn Kernel,
    parent: Option<&mut Box<dyn Kernel>>,
    kind: Kind,
    form: Form,
    index: usize,
    output: &str,
    cycle: u64,
    engine: Engine,
) -> Value {
    if let Some(parent) = parent {
        parent.put_coordinates(&[cycle]);
        for member in ["b.lo", "b.hi", "deep.inner.a"] {
            parent.pull(member);
        }
    }
    k.put_coordinates(&[cycle]);
    if kind == Kind::Body {
        let stream = k
            .traverse(0)
            .unwrap_or_else(|e| panic!("{engine}: traversal: {e}"));
        let mut act = stream
            .activation_on(0, engine)
            .unwrap_or_else(|e| panic!("{engine}: activation: {e}"));
        return act.cycle(cycle).pull(output);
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
        _ => k.pull(output),
    }
}

/// The cell a case is: its kind, form, position and predicate as
/// written.
fn cell(kind: Kind, form: Form, case: &Case) -> String {
    let position = &POSITIONS[case.position];
    format!(
        "{kind:?} {form:?} {} ({}), `{}`",
        position.what,
        if case.dotted { "path" } else { "wire" },
        spelt(position.text, case.dotted)
    )
}

/// Every position over every kind of record a predicate reads, in every
/// form, on every engine and in every provenance mode: each builds, and
/// each answers, at every cycle, what is computed here, with the
/// member's path as with its wire. The cells that differ, or that the
/// build refuses, are listed together, each once.
#[test]
fn a_members_placeholder_in_a_predicate_reads_the_members_wire() {
    let mut wrong: Vec<String> = Vec::new();
    let mut note = |cell: String, what: String| {
        if !wrong.iter().any(|w| w.starts_with(&format!("{cell}:"))) {
            wrong.push(format!("{cell}: {what}"));
        }
    };
    for kind in KINDS {
        let all = cases(kind);
        for form in FORMS {
            if !kind.holds(form) {
                continue;
            }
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
                for ((mut k, mut parent), named) in runs {
                    for cycle in 0..6u64 {
                        for (index, case) in named.iter().enumerate() {
                            let position = &POSITIONS[case.position];
                            let want = expected(form, position, moving(cycle));
                            let got = read(
                                k.as_mut(),
                                parent.as_mut(),
                                kind,
                                form,
                                index,
                                &case.output,
                                cycle,
                                engine,
                            );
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

/// A tile's `@for` predicate sees only the projection's elements, so a
/// member's placeholder is refused as the member's wire is, each named
/// as written, on every engine.
#[test]
fn a_tiles_predicate_refuses_a_members_placeholder_as_it_refuses_the_wire() {
    for engine in every_mode() {
        for written in ["{b.lo}", "{b__lo}"] {
            let src = format!(
                "input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n{MODULES}{MOVING}\
                 tile t := \"@for x in vals where {{x}} > {written} sep ',' {{${{x}}}}\"\n"
            );
            match build(&src, engine) {
                Err(e) => assert_eq!(
                    e,
                    format!(
                        "tile 't': projection `for x in vals where {{x}} > {written}`: predicate \
                         placeholder `{written}` names a wire outside the comprehension; a \
                         projection's predicate sees only its elements"
                    ),
                    "{engine}"
                ),
                Ok(Some(_)) => panic!("{engine}: built\n{src}"),
                Ok(None) => {}
            }
        }
    }
}

/// A member's placeholder whose base is no record, or names a member the
/// record lacks, at its end or on a nested path, or ends at a member that
/// is itself a record, is refused at build with the one reason, in a
/// `fold`, a producer, a `for` statement and a derivation, on every
/// engine.
#[test]
fn a_members_placeholder_the_scope_has_no_wire_for_is_refused_at_build() {
    let head = format!(
        "input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n{MODULES}{MOVING}n := cycle + 1\n"
    );
    let line = head.lines().count() + 1;
    let reasons = [
        (
            "{b.nosuch}",
            "predicate placeholder `{b.nosuch}`: `b` has members `lo`, `hi`, and no member `nosuch`",
        ),
        (
            "{deep.inner.zz}",
            "predicate placeholder `{deep.inner.zz}`: `deep.inner` has members `a`, `b`, and no member `zz`",
        ),
        (
            "{n.lo}",
            "predicate placeholder `{n.lo}`: `n` is neither a record nor a cursor in this scope, so it has no `lo`",
        ),
    ];
    for engine in every_mode() {
        for (written, reason) in reasons {
            let predicate = format!("{{x}} > {written}");
            let forms = [
                (
                    format!("o := fold(for x in vals where {predicate}, u64_add(_, _), 0)\n"),
                    format!("`fold(for x in vals where {predicate}, …)` at line {line}, col 6"),
                ),
                (
                    format!(
                        "p := for x in vals where {predicate}\no := fold(p, u64_add(_, _), 0)\n"
                    ),
                    // The fold over the producer is built first.
                    format!("`fold(for p, …)` at line {}, col 6", line + 1),
                ),
                (
                    format!("for x in vals where {predicate} {{\n    o := x\n}}\n"),
                    format!("`for x in vals where {predicate}` at line {line}, col 1"),
                ),
                (
                    format!(
                        "q := for x in vals\nd := for q where {predicate} where {{x}} != 9\n\
                         o := fold(d, u64_add(_, _), 0)\n"
                    ),
                    format!("`fold(for d, …)` at line {}, col 6", line + 2),
                ),
            ];
            for (body, at) in forms {
                let src = format!("{head}{body}");
                match build(&src, engine) {
                    Err(e) => assert_eq!(e, format!("{at}: {reason}"), "{engine}\n{src}"),
                    Ok(Some(_)) => panic!("{engine}: built\n{src}"),
                    Ok(None) => {}
                }
            }
        }
        // A source's placeholder of a member's path is refused for the
        // same reasons, whole and inside an expression.
        for (source, written, reason) in [
            ("{b.nosuch}", "{b.nosuch}", reasons[0].1),
            ("vec_tail(vals, {b.nosuch})", "{b.nosuch}", reasons[0].1),
            ("0..{n.lo}", "{n.lo}", reasons[2].1),
        ] {
            let src = format!("{head}o := fold(for x in {source}, u64_add(_, _), 0)\n");
            let reason = reason.replace(
                &format!("predicate placeholder `{written}`"),
                &format!("source placeholder `{written}`"),
            );
            match build(&src, engine) {
                Err(e) => assert_eq!(
                    e,
                    format!("`fold(for x in {source}, …)` at line {line}, col 6: {reason}"),
                    "{engine}"
                ),
                Ok(Some(_)) => panic!("{engine}: built\n{src}"),
                Ok(None) => {}
            }
        }
        // A module's record parameter lacks the member as the record
        // the caller passed does, named as the module writes it.
        let module = format!(
            "input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n{MODULES}\
             m(vals: vec_u64, b: {{lo: u64, hi: u64}}) -> (o: u64) := {{\n    \
             o := fold(for x in vals where {{x}} > {{b.nosuch}}, u64_add(_, _), 0)\n}}\n\
             r := m(vals, mk(cycle % 3, 4))\n"
        );
        let at = module
            .lines()
            .position(|l| l.contains("fold("))
            .expect("the fold")
            + 1;
        match build(&module, engine) {
            Err(e) => assert_eq!(
                e,
                format!(
                    "`fold(for x in vals where {{x}} > {{b.nosuch}}, …)` at line {at}, col 10: \
                     predicate placeholder `{{b.nosuch}}`: `b` has members `lo`, `hi`, and no \
                     member `nosuch`"
                ),
                "{engine}"
            ),
            Ok(Some(_)) => panic!("{engine}: built\n{module}"),
            Ok(None) => {}
        }
    }
}

/// A scope module refuses a member its parent's record lacks in a
/// predicate of the module, in every form, with the reason it refuses the
/// member for in a binding of the module: the members the record has.
#[test]
fn a_member_the_parents_record_lacks_is_refused_in_a_scope_module_as_in_a_binding() {
    let parent =
        format!("input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n{MODULES}{MOVING}");
    let reason = "`b` has members `lo`, `hi`, and no member `nosuch`";
    let predicate = "{x} > {b.nosuch}";
    for engine in every_mode() {
        let refusal = |src: &str| match kernel(Some(&parent), src, engine) {
            Err(e) => Some(e),
            Ok(Some(_)) => panic!("{engine}: built\n{src}"),
            Ok(None) => None,
        };
        let Some(binding) = refusal("y := b.nosuch\n") else {
            continue;
        };
        assert_eq!(
            binding,
            format!("compile error: `b.nosuch` at line 1, col 6: {reason}"),
            "{engine}"
        );
        for form in FORMS {
            let src = format!("input cycle: u64\n{}", statements(form, 0, predicate));
            let Some(got) = refusal(&src) else {
                continue;
            };
            assert!(
                got.starts_with("compile error: ")
                    && got.ends_with(&format!("predicate placeholder `{{b.nosuch}}`: {reason}")),
                "{engine} {form:?}: {got}\n{src}"
            );
        }
    }
}

/// A predicate that is no expression is refused naming its placeholders
/// as it writes them, a member's path among them, on every engine.
#[test]
fn a_predicate_that_is_no_expression_names_its_placeholders_as_written() {
    let src = format!(
        "input cycle: u64\nextern vals: vec_u64 = [1, 2, 3, 4, 5]\n{MODULES}{MOVING}\
         o := fold(for x in vals where {{x}} >ere {{x}} > {{b.lo}}, u64_add(_, _), 0)\n"
    );
    let line = src.lines().count();
    for engine in every_mode() {
        match build(&src, engine) {
            Err(e) => assert_eq!(
                e,
                format!(
                    "`for x in vals where {{x}} >ere {{x}} > {{b.lo}}` at line {line}, \
                     col 11: the predicate `{{x}} >ere {{x}} > {{b.lo}}` is no expression: \
                     expected end of expression at line 1, col 18, got `{{x}}`"
                ),
                "{engine}"
            ),
            Ok(Some(_)) => panic!("{engine}: built\n{src}"),
            Ok(None) => {}
        }
    }
}

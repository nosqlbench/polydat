// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A list of strings (`vec_str`, type_system.md §1.7.1) on every engine
//! and provenance mode: its list families, its conversions to and from
//! its text and its JSON, a host's writes of one, a binder's copy and a
//! `shared` cell of one, a `for` over one, and what a tile, `to_json`,
//! interpolation, `type_of` and `debug_repr` make of one.

use polydat::ast::{PortType, SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile_polydat_kernel_with_options};
use polydat::kernel::{WriteError, bind_under, propagate_inputs};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// A list of strings of `items`.
fn list(items: &[&str]) -> Value {
    Value::VecStr(SliceArc::from_vec(
        items.iter().map(|s| (*s).into()).collect(),
    ))
}

/// A string.
fn text(s: &str) -> Value {
    Value::Str(s.into())
}

/// Every engine in every provenance mode it builds, the interpreter
/// with cones off, on and forced, and pure native when `pure` and the
/// build has the jit. A mode an engine does not have is refused at the
/// build, and [`build`] skips it.
fn engines(pure: bool) -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Interpreter(JitMode::Force));
    }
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
            if pure {
                all.push(Engine::PureNative(mode));
            }
        }
    }
    all
}

/// `src` on `engine`, or `None` for a provenance mode the engine does
/// not have.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    let options = CompileOptions {
        engine,
        ..CompileOptions::default()
    };
    match compile_polydat_kernel_with_options(src, &options, None) {
        Ok(k) => Some(k),
        Err(KernelError::Refused { .. })
            if !matches!(
                engine,
                Engine::Interpreter(_)
                    | Engine::Closures(Provenance::Raw)
                    | Engine::Native(Provenance::Raw)
                    | Engine::PureNative(Provenance::Raw)
            ) =>
        {
            None
        }
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// `name` pulled, or what the pull failed with.
fn try_pull(k: &mut dyn Kernel, name: &str) -> Result<Value, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(name))).map_err(payload_text)
}

// ── the list families ───────────────────────────────────────────────

/// Every family over the extern lists `a` and `b` and the extern `x`,
/// at the index `cycle`.
const FAMILIES: &str = "\
len := vec_len_str(a)
at := vec_at_str(a, cycle)
lo := vec_min_str(a)
hi := vec_max_str(a)
has := vec_contains_str(a, x)
pos := vec_position_str(a, x)
below := vec_count_below_str(a, x)
both := vec_intersect_count_str(a, b)
same_set := vec_set_eq_str(a, b)
same := vec_eq_str(a, b)
";

/// The outputs of [`FAMILIES`], in the order [`ListCase::want`] gives
/// them.
const OUTPUTS: [&str; 10] = [
    "len", "at", "lo", "hi", "has", "pos", "below", "both", "same_set", "same",
];

/// A case of [`FAMILIES`]: the lists, the string asked about, the index
/// read, and what the outputs answer. `at`, `lo` and `hi` are `None`
/// where no string exists; `counts` is `has`, `pos`, `below`, `both`
/// and `same_set`, where `has` and `same_set`, truth values, are
/// written `1` for `true` and `0` for `false`.
struct ListCase {
    label: &'static str,
    a: &'static [&'static str],
    b: &'static [&'static str],
    x: &'static str,
    cycle: u64,
    at: Option<&'static str>,
    lo: Option<&'static str>,
    hi: Option<&'static str>,
    counts: [u64; 5],
    same: bool,
}

impl ListCase {
    fn want(&self) -> Vec<Value> {
        let elem = |v: Option<&str>| v.map_or(Value::None, text);
        let mut want = vec![
            Value::U64(self.a.len() as u64),
            elem(self.at),
            elem(self.lo),
            elem(self.hi),
        ];
        // `has` and `same_set` answer a `bool`; the rest are counts.
        want.extend(self.counts.iter().enumerate().map(|(i, &n)| {
            if i == 0 || i == 4 {
                Value::Bool(n == 1)
            } else {
                Value::U64(n)
            }
        }));
        want.push(Value::Bool(self.same));
        want
    }

    /// Whether some output of the case is `None`, which pure native
    /// cannot carry.
    fn answers_none(&self) -> bool {
        self.at.is_none() || self.lo.is_none()
    }
}

fn list_cases() -> Vec<ListCase> {
    vec![
        ListCase {
            label: "a list with a repeat",
            a: &["pear", "apple", "fig", "pear"],
            b: &["fig", "apple", "pear"],
            x: "pear",
            cycle: 1,
            at: Some("apple"),
            lo: Some("apple"),
            hi: Some("pear"),
            counts: [1, 0, 2, 3, 1],
            same: false,
        },
        ListCase {
            label: "a string the list does not hold",
            a: &["pear", "apple", "fig", "pear"],
            b: &["fig", "kiwi"],
            x: "grape",
            cycle: 4,
            at: None,
            lo: Some("apple"),
            hi: Some("pear"),
            counts: [0, 4, 2, 1, 0],
            same: false,
        },
        // Byte order: an upper-case letter is below every lower-case
        // one, a prefix below what extends it, and the empty string
        // below everything.
        ListCase {
            label: "byte order",
            a: &["a", "B", "ab", ""],
            b: &["", "B", "ab", "a"],
            x: "a",
            cycle: 3,
            at: Some(""),
            lo: Some(""),
            hi: Some("ab"),
            counts: [1, 0, 2, 4, 1],
            // The same set in another order is another list.
            same: false,
        },
        // Strings are equal by their bytes: `é` precomposed is not `e`
        // and a combining accent.
        ListCase {
            label: "text that needs escaping and two spellings of é",
            a: &["q\"uote", "\u{e9}", "back\\slash"],
            b: &["e\u{301}", "q\"uote"],
            x: "e\u{301}",
            cycle: 0,
            at: Some("q\"uote"),
            lo: Some("back\\slash"),
            hi: Some("\u{e9}"),
            counts: [0, 3, 1, 1, 0],
            same: false,
        },
        ListCase {
            label: "two empty lists",
            a: &[],
            b: &[],
            x: "",
            cycle: 0,
            at: None,
            lo: None,
            hi: None,
            counts: [0, 0, 0, 0, 1],
            same: true,
        },
        ListCase {
            label: "a list against an empty one",
            a: &["only"],
            b: &[],
            x: "only",
            cycle: 0,
            at: Some("only"),
            lo: Some("only"),
            hi: Some("only"),
            counts: [1, 0, 0, 0, 0],
            same: false,
        },
    ]
}

/// The text a list is written as, which `str_to_vec_str` reads.
fn list_text(items: &[&str]) -> Value {
    Value::Str(
        serde_json::to_string(items)
            .expect("strings serialize")
            .into(),
    )
}

/// Run `cases` through `src` on every engine, setting each case's lists
/// with `set_lists` and its `x`, and check every output. Pure native
/// runs the cases that answer no `None`.
fn check_cases(
    src: &str,
    cases: &[ListCase],
    set_lists: impl Fn(&mut dyn Kernel, &ListCase) -> Result<(), WriteError>,
) {
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        let pure = matches!(engine, Engine::PureNative(_));
        for (step, case) in cases.iter().enumerate() {
            if pure && case.answers_none() {
                continue;
            }
            set_lists(k.as_mut(), case)
                .unwrap_or_else(|e| panic!("{engine} {}: set the lists: {e}", case.label));
            k.set_input("x", text(case.x))
                .unwrap_or_else(|e| panic!("{engine}: set x: {e}"));
            k.set_inputs(&[case.cycle]);
            let want = case.want();
            // Forwards and backwards on alternate cases, so an output
            // read before or after the ones sharing its inputs answers
            // alike.
            let order: Vec<usize> = if step % 2 == 0 {
                (0..OUTPUTS.len()).collect()
            } else {
                (0..OUTPUTS.len()).rev().collect()
            };
            for i in order {
                let got = k.pull(OUTPUTS[i]);
                assert_eq!(
                    got, want[i],
                    "{engine} {}: {}\n{src}",
                    case.label, OUTPUTS[i]
                );
            }
        }
    }
}

/// Every list family answers the same over a list of strings on every
/// engine and provenance mode, over extern lists and over lists parsed
/// from text externs that have a value when the program is built.
#[test]
fn every_string_list_family_answers_alike_on_every_engine() {
    let cases = list_cases();
    let externs = format!(
        "input cycle: u64\nextern a: vec_str\nextern b: vec_str\nextern x: str\n{FAMILIES}"
    );
    check_cases(&externs, &cases, |k, case| {
        k.set_input("a", list(case.a))?;
        k.set_input("b", list(case.b))
    });
    check_cases(&placed_program(), &cases, |k, case| {
        k.set_input("s", list_text(case.a))?;
        k.set_input("r", list_text(case.b))
    });
}

/// [`FAMILIES`] over lists parsed from text externs that have a value
/// when the program is built, so each node is placed as it is for a
/// value.
fn placed_program() -> String {
    format!(
        "input cycle: u64\n\
         extern s: str = \"[\\\"b\\\", \\\"a\\\"]\"\n\
         extern r: str = \"[\\\"a\\\"]\"\n\
         extern x: str = \"a\"\n\
         a := str_to_vec_str(s)\n\
         b := str_to_vec_str(r)\n\
         {FAMILIES}"
    )
}

/// Every list node over a list of strings runs in native code, as its
/// siblings do: on native in a native segment, and on the interpreter
/// in a cone.
#[test]
fn every_string_list_node_runs_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    let src = placed_program();
    for engine in [
        Engine::Native(Provenance::Auto),
        Engine::Native(Provenance::Raw),
        Engine::Interpreter(JitMode::Force),
    ] {
        let k = build(&src, engine).expect("builds");
        let regions = k.regions();
        for name in OUTPUTS.iter().chain(["a"].iter()) {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            assert_eq!(node.not_native, None, "{engine}: `{name}`");
        }
    }
}

/// Pure native keeps no `None`: the least, the greatest and an element
/// past the end of a list of strings fail there by name, and answer as
/// on every engine when the string exists.
#[test]
fn pure_native_refuses_a_string_that_is_not_there_by_name() {
    if !cfg!(feature = "jit") {
        return;
    }
    let engine = Engine::PureNative(Provenance::Auto);
    for (node, args) in [
        ("vec_min_str", "a"),
        ("vec_max_str", "a"),
        ("vec_at_str", "a, cycle"),
    ] {
        let src = format!("input cycle: u64\nextern a: vec_str\nout := {node}({args})\n");
        let mut k = build(&src, engine).expect("builds");
        k.set_input("a", list(&["only"])).unwrap();
        k.set_inputs(&[0]);
        assert_eq!(k.pull("out"), text("only"), "{node}");
        k.set_input("a", list(&[])).unwrap();
        let failure = try_pull(k.as_mut(), "out").expect_err("pure native cannot answer None");
        assert!(
            failure.contains(&format!("{node} answered None")),
            "{failure}"
        );
    }
}

/// `vec_at_str` past the end is `None` on every engine that keeps one,
/// and an empty string at the index is a string.
#[test]
fn a_string_past_the_end_is_none_and_an_empty_one_is_a_string() {
    let src = "input cycle: u64\nextern v: vec_str\nat := vec_at_str(v, cycle)\n";
    for engine in engines(false) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_input("v", list(&[""])).unwrap();
        k.set_inputs(&[0]);
        assert_eq!(k.pull("at"), text(""), "{engine}: element 0");
        k.set_inputs(&[1]);
        assert_eq!(k.pull("at"), Value::None, "{engine}: past the end");
    }
}

// ── conversions ─────────────────────────────────────────────────────

/// A list of strings converts to its text and its JSON and back, by the
/// catalog's adapters and by `str_to_vec_str`, with the same values on
/// every engine; the assembler inserts the total conversions where a
/// list feeds a `str` or `json` port.
#[test]
fn a_list_of_strings_converts_to_and_from_its_text_and_json_on_every_engine() {
    let src = "input cycle: u64\n\
               extern v: vec_str\n\
               as_text := __vec_str_to_str(v)\n\
               as_json := __vec_str_to_json(v)\n\
               from_text := str_to_vec_str(as_text)\n\
               from_text_adapter := __str_to_vec_str(as_text)\n\
               from_json := __json_to_vec_str(as_json)\n\
               auto_text := str_upper(v)\n\
               auto_json := json_to_str(v)\n";
    let items = ["a", "b \"c\"", "", "\u{e9}\n"];
    let written = r#"["a","b \"c\"","","é\n"]"#;
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_input("v", list(&items)).unwrap();
        k.set_inputs(&[0]);
        assert_eq!(k.pull("as_text"), text(written), "{engine}");
        assert_eq!(
            k.pull("as_json"),
            Value::Json(std::sync::Arc::new(serde_json::json!(items))),
            "{engine}"
        );
        for back in ["from_text", "from_text_adapter", "from_json"] {
            assert_eq!(k.pull(back), list(&items), "{engine}: {back}");
        }
        assert_eq!(
            k.pull("auto_text"),
            text(&written.to_uppercase()),
            "{engine}"
        );
        assert_eq!(k.pull("auto_json"), text(written), "{engine}");
    }
}

/// Text that is not a JSON array of strings is refused by name, by the
/// public parse and by the catalog's, on every engine; a number is not
/// read as its text.
#[test]
fn text_that_is_not_a_list_of_strings_is_refused_by_name() {
    let src = "input cycle: u64\nextern s: str\nextern j: json\n\
               out := str_to_vec_str(s)\nadapted := __str_to_vec_str(s)\n\
               from_json := __json_to_vec_str(j)\n";
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_inputs(&[0]);
        k.set_input(
            "j",
            Value::Json(std::sync::Arc::new(serde_json::json!(["a", 1]))),
        )
        .unwrap();
        for (s, why) in [
            ("[\"a\", 1]", "element 1 is not a string"),
            ("{\"a\": 1}", "parsed JSON is not an array"),
            ("[\"a\"", "cannot parse"),
        ] {
            k.set_input("s", text(s)).unwrap();
            let failure = try_pull(k.as_mut(), "out").expect_err(s);
            assert!(
                failure.contains("str_to_vec_str:") && failure.contains(why),
                "{engine}: {failure}"
            );
            let failure = try_pull(k.as_mut(), "adapted").expect_err(s);
            assert!(
                failure.contains("__str_to_vec_str:") && failure.contains(why),
                "{engine}: {failure}"
            );
        }
        let failure = try_pull(k.as_mut(), "from_json").expect_err("a number element");
        assert!(
            failure.contains("__json_to_vec_str: element 1 is not a string"),
            "{engine}: {failure}"
        );
    }
}

// ── writes, binders and cells ───────────────────────────────────────

/// A host writes a list of strings to a `vec_str` input and nothing
/// else; an input of a type that varies (`dyn`) reads text as the list
/// it spells, by the catalog, on every engine.
#[test]
fn a_vec_str_input_takes_a_list_and_a_dyn_input_converts_text() {
    let src = "input cycle: u64\nextern v: vec_str\nextern d: dyn\n\
               n := vec_len_str(v)\nm := vec_len_str(d)\n";
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_inputs(&[0]);
        k.set_input("v", list(&["a", "b"])).unwrap();
        assert_eq!(k.pull("n"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("v"), list(&["a", "b"]), "{engine}: read back");
        for wrong in [text("[\"a\"]"), Value::VecI64(SliceArc::from_vec(vec![1]))] {
            assert_eq!(
                k.set_input("v", wrong.clone()),
                Err(WriteError::TypeMismatch {
                    slot: "v".into(),
                    expected: PortType::VecStr,
                    got: wrong.port_type().expect("a value"),
                }),
                "{engine}: {wrong:?}"
            );
        }
        assert_eq!(k.pull("n"), Value::U64(2), "{engine}: after the refusals");
        // A write is a change whatever the value: the same list again.
        k.set_input("v", list(&["a", "b"])).unwrap();
        assert_eq!(k.pull("n"), Value::U64(2), "{engine}: rewritten");

        k.set_input("d", text("[\"x\", \"y\", \"z\"]")).unwrap();
        assert_eq!(k.pull("m"), Value::U64(3), "{engine}: text");
        k.set_input("d", list(&["x"])).unwrap();
        assert_eq!(k.pull("m"), Value::U64(1), "{engine}: a list");
    }
}

/// The engines of a parent and child pair.
fn pairing_engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Interpreter(JitMode::Force));
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

const CHILD: &str = "input cycle: u64\nextern names: vec_str\n\
                     n := vec_len_str(names)\nfirst := vec_at_str(names, 0)\n";

/// A binder copies a parent's list of strings into a child's `vec_str`
/// input, by `bind_under` and by `propagate_inputs`, on every engine
/// pair, and the child's list is its own: the parent's next write does
/// not reach a copy.
#[test]
fn a_binder_copies_a_list_of_strings() {
    for parent_engine in pairing_engines() {
        for child_engine in pairing_engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut parent = build("extern names: vec_str\n", parent_engine).expect("builds");
            parent.set_input("names", list(&["ab", "c"])).unwrap();
            let child = || build(CHILD, child_engine).expect("builds");
            let mut bound = bind_under(parent.as_ref(), child().into_program(), &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            bound.set_inputs(&[0]);
            assert_eq!(bound.pull("n"), Value::U64(2), "{pair}");
            assert_eq!(bound.pull("first"), text("ab"), "{pair}");

            let mut own = child();
            propagate_inputs(parent.as_ref(), own.as_mut())
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            own.set_inputs(&[0]);
            assert_eq!(own.pull("first"), text("ab"), "{pair}");

            parent.set_input("names", list(&["z"])).unwrap();
            assert_eq!(
                own.pull("first"),
                text("ab"),
                "{pair}: a copy is the child's"
            );
            propagate_inputs(parent.as_ref(), own.as_mut())
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(own.pull("n"), Value::U64(1), "{pair}: copied again");
        }
    }
}

/// A `shared` register of a list of strings carries the parent's list
/// to a child bound to it, and a child's write goes through to the
/// parent; a parent's computed list reaches a bound child at each of
/// the parent's writes. On every engine pair.
#[test]
fn a_shared_cell_carries_a_list_of_strings() {
    for parent_engine in pairing_engines() {
        for child_engine in pairing_engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let mut root = build(
                "input cycle: u64\nshared names := str_to_vec_str(\"[\\\"p\\\", \\\"q\\\"]\")\n",
                parent_engine,
            )
            .expect("builds");
            root.init().unwrap_or_else(|e| panic!("{pair}: {e}"));
            let child = build(CHILD, child_engine).expect("builds");
            let mut kid = bind_under(root.as_ref(), child.into_program(), &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            kid.set_inputs(&[0]);
            assert_eq!(kid.pull("first"), text("p"), "{pair}");
            kid.set_input("names", list(&["r", "s", "t"]))
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            assert_eq!(kid.pull("n"), Value::U64(3), "{pair}");
            assert_eq!(
                root.pull("names"),
                list(&["r", "s", "t"]),
                "{pair}: written through"
            );

            let mut computed = build(
                "input cycle: u64\nnames := str_to_vec_str(printf(\"[\\\"n{}\\\"]\", cycle))\n",
                parent_engine,
            )
            .expect("builds");
            let child = build(CHILD, child_engine).expect("builds");
            let mut reads = bind_under(computed.as_ref(), child.into_program(), &[])
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            for c in [3, 7] {
                computed.set_inputs(&[c]);
                assert_eq!(computed.pull("names"), list(&[&format!("n{c}")]), "{pair}");
                reads.set_inputs(&[0]);
                assert_eq!(reads.pull("first"), text(&format!("n{c}")), "{pair}");
            }
        }
    }
}

// ── reading a list of strings ───────────────────────────────────────

/// A `for` over a list of strings binds each string, a `str`, and a
/// clause over one of those strings reads its tokens, on every engine;
/// a tile's projection over the list renders each string.
#[test]
fn a_for_over_a_list_of_strings_binds_each_string() {
    let src = "input cycle: u64\n\
               xs := str_to_vec_str(\"[\\\"alpha 7\\\", \\\"\\\", \\\"b\\\"]\")\n\
               for p in xs {\n    out := p\n}\n\
               tile t : json := [ @for p in xs { ${p} } ]\n\
               tile c : text := \"@for p in xs sep \\\"|\\\" {<${p}>}\"\n";
    let tokens = "input cycle: u64\n\
                  xs := str_to_vec_str(\"[\\\"alpha 7\\\"]\")\n\
                  for p in xs, q in p {\n    out := q\n}\n";
    for engine in engines(true) {
        let Some(mut root) = build(src, engine) else {
            continue;
        };
        root.set_inputs(&[0]);
        assert_eq!(
            root.pull("t").to_display_string(),
            "[ \"alpha 7\",\"\",\"b\" ]",
            "{engine}"
        );
        assert_eq!(
            root.pull("c").to_display_string(),
            "<alpha 7>|<>|<b>",
            "{engine}"
        );
        let stream = root.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let got: Vec<Value> = (0..stream.len())
            .map(|i| {
                stream
                    .activation(i)
                    .unwrap_or_else(|e| panic!("{engine}: {e}"))
                    .cycle(0)
                    .pull("out")
            })
            .collect();
        assert_eq!(got, vec![text("alpha 7"), text(""), text("b")], "{engine}");

        let Some(mut root) = build(tokens, engine) else {
            continue;
        };
        let stream = root.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let got: Vec<Value> = (0..stream.len())
            .map(|i| stream.activation(i).unwrap().cycle(0).pull("out"))
            .collect();
        assert_eq!(got, vec![text("alpha"), Value::U64(7)], "{engine}: tokens");
    }
}

/// A list stays a list in a tile: at a JSON value position a list of
/// strings is its JSON array and a numeric list its JSON array, bare;
/// in a JSON string, a `text` tile and a `csv` field the same array is
/// text, escaped or quoted as the position requires; declared `: str`
/// it is the catalog's text. On every engine.
#[test]
fn a_tile_writes_a_list_as_a_list() {
    let src = "input cycle: u64\n\
               extern s: vec_str\n\
               v := str_to_vec_i32(\"[1, -2]\")\n\
               tile j : json := {\"s\": ${s}, \"v\": ${v}, \"in\": \"${s}\", \"t\": ${s: str}}\n\
               tile t : text := \"s=${s} v=${v}\"\n\
               tile c : csv := \"${s},${v}\"\n";
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_input("s", list(&["a", "b,\"c"])).unwrap();
        k.set_inputs(&[0]);
        let array = r#"["a","b,\"c"]"#;
        let escaped = r#"[\"a\",\"b,\\\"c\"]"#;
        assert_eq!(
            k.pull("j").to_display_string(),
            format!(
                "{{\"s\": {array}, \"v\": [1,-2], \"in\": \"{escaped}\", \"t\": \"{escaped}\"}}"
            ),
            "{engine}"
        );
        assert_eq!(
            k.pull("t").to_display_string(),
            format!("s={array} v=[1,-2]"),
            "{engine}"
        );
        assert_eq!(
            k.pull("c").to_display_string(),
            r#""[""a"",""b,\""c""]","[1,-2]""#,
            "{engine}"
        );
    }
}

/// `to_json`, interpolation, `type_of`, `debug_repr` and a list's truth
/// read a list of strings as the list it is, on every engine.
#[test]
fn a_list_of_strings_reads_as_itself_everywhere() {
    let src = "input cycle: u64\n\
               extern s: vec_str\n\
               j := to_json(s)\n\
               i := \"names={s}\"\n\
               t := type_of(s)\n\
               d := debug_repr(s)\n\
               full := if(s, 1, 0)\n";
    for engine in engines(true) {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.set_inputs(&[0]);
        k.set_input("s", list(&["x", "y"])).unwrap();
        assert_eq!(
            k.pull("j"),
            Value::Json(std::sync::Arc::new(serde_json::json!(["x", "y"]))),
            "{engine}"
        );
        assert_eq!(k.pull("i"), text(r#"names=["x","y"]"#), "{engine}");
        assert_eq!(k.pull("t"), text("vec_str"), "{engine}");
        assert!(
            k.pull("d").to_display_string().starts_with("VecStr("),
            "{engine}"
        );
        assert_eq!(k.pull("full"), Value::U64(1), "{engine}");
        k.set_input("s", list(&[])).unwrap();
        assert_eq!(k.pull("full"), Value::U64(0), "{engine}: empty is false");
    }
}

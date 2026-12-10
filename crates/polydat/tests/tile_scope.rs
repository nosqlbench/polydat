// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What a tile reads from the scope it is written in, on every engine
//! (polytile.md §5.3, §5.4, §7.2): a wire wherever it is declared, a
//! projection's elements with the types their sources give them, as a
//! `for` statement over the same comprehension binds them, and a hole
//! whose wire is `None`.

use polydat::dsl::compile::compile_polydat_interpreter_with_log;
use polydat::dsl::compile_polydat_with;
use polydat::dsl::events::{CompileEvent, CompileEventLog};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine a tile renders on: the interpreter with its cones off,
/// chosen and forced, the closure tier, the hybrid kernel and pure
/// native.
fn engines() -> Vec<Engine> {
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        engines.push(Engine::Native(Provenance::Auto));
        engines.push(Engine::PureNative(Provenance::Auto));
    }
    engines
}

fn compile(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile_polydat_with(src, engine)
        .unwrap_or_else(|e| panic!("{engine}: compile failed: {e}\n{src}"))
}

/// The tile `t` of `src` at cycle 1 on each of `engines`, which must
/// all write the same bytes.
fn render_on(src: &str, engines: &[Engine]) -> String {
    let mut rendered: Option<String> = None;
    for &engine in engines {
        let mut k = compile(src, engine);
        k.set_inputs(&[1]);
        let text = k.pull("t").to_display_string();
        match &rendered {
            None => rendered = Some(text),
            Some(first) => assert_eq!(&text, first, "{engine} against {}\n{src}", engines[0]),
        }
    }
    rendered.expect("at least one engine")
}

/// The tile `t` of `src` at cycle 1, the same on every engine.
fn render(src: &str) -> String {
    render_on(src, &engines())
}

/// A tile reads the wires of its scope wherever they are declared: a
/// hole, a branch condition, a projection's source and a projection's
/// body render the same bytes with the tile above the wires it reads
/// as below them, on every engine, with each wire's own type.
#[test]
fn a_tile_reads_a_wire_declared_after_it_on_every_engine() {
    // The lead: a projection body reading a wire bound below the tile.
    let body = "tile t := { @for k in 1..3 { ${mod(x, 10)} } }\n";
    let after = format!("input cycle: u64\n{body}x := hash(cycle)\n");
    let before = format!("input cycle: u64\nx := hash(cycle)\n{body}");
    assert_eq!(render(&after), render(&before));

    // Every kind of read, and every type: a string, a float, an
    // extern, a `const`, a generator source, a branch condition, a
    // nested projection.
    let wires = "x := hash(cycle)\ny := \"str\"\nf := 1.5\nextern e: str = \"ext\"\n\
                 const limit := 42\ngen := hash_range(x, 5)\nwords := \"a, 2\"\n";
    let tile = "tile t : json := {\"y\": ${y}, \"f\": ${f}, \"g\": ${f + 1.0}, \"e\": ${e}, \
                \"big\": @if limit > 5 { true } @else { false }, \
                \"body\": [@for k in 1..3 { {\"y\": ${y}, \"f\": ${f}, \"m\": ${mod(x, 10) + k}, \"e\": ${e}, \"l\": ${limit}} }], \
                \"gen\": [@for j in gen { ${j} }], \"words\": [@for w in words { ${w} }], \
                \"nested\": [@for a in 1..3 { [@for b in 1..3 { \"${y}${a + b}\" }] }]}\n";
    let after = format!("input cycle: u64\n{tile}{wires}");
    let before = format!("input cycle: u64\n{wires}{tile}");
    let text = render(&after);
    assert_eq!(text, render(&before));
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(doc["y"], "str", "{text}");
    assert_eq!(doc["f"], 1.5, "{text}");
    assert_eq!(doc["g"], 2.5, "{text}");
    assert_eq!(doc["e"], "ext", "{text}");
    assert_eq!(doc["big"], true, "{text}");
    assert_eq!(doc["body"][1]["y"], "str", "{text}");
    assert_eq!(doc["body"][1]["l"], 42, "{text}");
    assert_eq!(doc["words"], serde_json::json!(["a", 2]), "{text}");
    assert_eq!(doc["nested"][1][0], "str3", "{text}");
}

/// A tile that reads another tile is lowered after it wherever each is
/// written: a later tile of the same encoding is spliced, one of
/// another encoding is read as the string wire it is, and a binding
/// between them reads the tile above it.
#[test]
fn a_tile_reads_a_tile_declared_after_it() {
    let src = "input cycle: u64\n\
        tile t : json := {\"inner\": ${inner}, \"msg\": ${msg}, \"loud\": ${loud}}\n\
        loud := str_upper(msg)\n\
        tile msg := \"${y}-${cycle}\"\n\
        tile inner : json := {\"x\": ${x}, \"xs\": [@for k in 0..2 { ${x + k} }]}\n\
        x := cycle + 10\n\
        y := \"str\"\n";
    assert_eq!(
        render(src),
        "{\"inner\": {\"x\": 11, \"xs\": [11,12]}, \"msg\": \"str-1\", \"loud\": \"STR-1\"}"
    );
}

/// A tile keeps its own place among the outputs of its scope, with the
/// holes it binds, whenever it is lowered.
#[test]
fn a_tile_lowered_late_keeps_its_place_among_the_outputs() {
    let src = "input cycle: u64\na := cycle + 1\n\
        tile first := \"${late} ${a}\"\n\
        b := a + 1\n\
        tile second := \"${late}${first}\"\n\
        c := b + 1\n\
        late := c * 2\n";
    for engine in engines() {
        let k = compile(src, engine);
        let named: Vec<String> = k
            .output_names()
            .into_iter()
            .filter(|n| !n.starts_with("__"))
            .collect();
        assert_eq!(
            named,
            ["cycle", "a", "first", "b", "second", "c", "late"],
            "{engine}"
        );
    }
    assert_eq!(render(&src.replace("second", "t")), "88 2");
}

/// A tile inside a module body and a tile inside a `for` body read the
/// wires of their scope wherever those are declared, as a tile of a
/// program does.
#[test]
fn a_tile_in_a_module_and_in_a_for_body_reads_a_wire_declared_after_it() {
    let module = "input cycle: u64\n\
        card(n: u64) -> (doc: str) := {\n\
            tile doc : json := {\"n\": ${n}, \"twice\": ${twice}, \"all\": [@for k in 0..2 { ${twice + k} }]}\n\
            twice := n * 2\n\
        }\n\
        t := card(cycle + 2)\n";
    assert_eq!(render(module), "{\"n\": 3, \"twice\": 6, \"all\": [6,7]}");

    let src = "input cycle: u64\nfor k in 1..3 {\n\
        tile cell : json := {\"k\": ${k}, \"late\": ${late}, \"xs\": [@for j in 0..2 { ${late + j} }]}\n\
        late := k * 10 + outer\n}\n\
        outer := cycle + 1\n";
    for engine in engines() {
        let mut k = compile(src, engine);
        k.set_inputs(&[1]);
        let mut stream = k.traverse(0).unwrap();
        let mut cells = Vec::new();
        while let Some(mut activation) = stream.advance().unwrap() {
            activation.for_each_cycle(|_, body| cells.push(body.pull("cell").to_display_string()));
        }
        assert_eq!(
            cells,
            [
                "{\"k\": 1, \"late\": 12, \"xs\": [12,13]}",
                "{\"k\": 2, \"late\": 22, \"xs\": [22,23]}"
            ],
            "{engine}"
        );
    }
}

/// A projection over a partition list binds each partition as the
/// partition it is, on every engine: a generator call, a cursor's
/// `partitions` projection with literal and with computed bounds, a
/// cursor declared after the tile, and the same sources one and two
/// projections down, where the projection's wire is cascaded.
#[test]
fn a_projection_over_partitions_binds_partitions_on_every_engine() {
    // The lead, as written.
    let src = "input cycle: u64\n\
        tile t := \"@for p in partitions(\\\"*/3\\\", 30) {${start_of(p)}}\"\n";
    assert_eq!(render(src), "01020");

    let src = "input cycle: u64\nextern total: u64 = 10\n\
        tile t : json := {\
        \"call\": [@for p in partitions(\"*/3\", 30) { [${start_of(p)}, ${end_of(p)}] }], \
        \"cursor\": [@for p in rows.partitions { [${start_of(p)}, ${end_of(p)}] }], \
        \"computed\": [@for p in wide.partitions { ${start_of(p)} }], \
        \"count\": ${partition_count(rows.partitions)}, \
        \"body\": [@for a in 1..3 { ${partition_count(rows.partitions) + a} }], \
        \"nested\": [@for a in 1..3 { [@for p in rows.partitions { ${start_of(p) + a} }] }], \
        \"deep\": [@for a in 1..2 { [@for b in 1..2 { [@for p in wide.partitions { ${start_of(p) + partition_count(rows.partitions)} }] }] }]}\n\
        cursor rows = range(0, 10) over \"*/4\"\n\
        cursor wide = range(0, total) over \"*/2\"\n";
    let doc: serde_json::Value = serde_json::from_str(&render(src)).unwrap();
    assert_eq!(
        doc,
        serde_json::json!({
            "call": [[0, 10], [10, 20], [20, 30]],
            "cursor": [[0, 3], [3, 5], [5, 8], [8, 10]],
            "computed": [0, 5],
            "count": 4,
            "body": [5, 6],
            "nested": [[1, 4, 6, 9], [2, 5, 7, 10]],
            "deep": [[[4, 9]]],
        })
    );
}

/// The type a `for` statement over `comprehension` gives its element
/// `k`, and what a `json` tile `[<hole>]` in its body renders per
/// activation, at cycle 1 on `engine`.
fn for_cells(
    preamble: &str,
    comprehension: &str,
    hole: &str,
    engine: Engine,
) -> (String, Vec<String>) {
    let src = format!("{preamble}for {comprehension} {{\n  tile cell : json := [{hole}]\n}}\n");
    let mut k = compile(&src, engine);
    let ty = k.traversals()[0]
        .elements
        .iter()
        .find(|(name, _)| name == "k")
        .map(|(_, ty)| ty.to_keyword().to_string())
        .unwrap_or_else(|| panic!("`for {comprehension}` binds no `k`"));
    k.set_inputs(&[1]);
    let mut stream = k
        .traverse(0)
        .unwrap_or_else(|e| panic!("{engine}: `for {comprehension}`: {e}"));
    let mut cells = Vec::new();
    while let Some(mut activation) = stream.advance().unwrap() {
        activation.for_each_cycle(|_, body| cells.push(body.pull("cell").to_display_string()));
    }
    (ty, cells)
}

/// The type the body of the first projection of tile `t` declares for
/// its element `k`.
fn projection_element_type(src: &str) -> String {
    let mut log = CompileEventLog::default();
    compile_polydat_interpreter_with_log(src, &mut log)
        .unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"));
    let body = log
        .events()
        .iter()
        .find_map(|e| match e {
            CompileEvent::TileCompiled { tile, bodies, .. } if tile == "t" => bodies.first(),
            _ => None,
        })
        .unwrap_or_else(|| panic!("tile `t` has no projection body\n{src}"))
        .clone();
    body.lines()
        .find_map(|line| line.strip_prefix("extern k: "))
        .unwrap_or_else(|| panic!("the body declares no `k`:\n{body}"))
        .to_string()
}

/// A projection's element reaches its body with the type its source
/// gives it and the value the source yields, as a `for` statement over
/// the same comprehension binds it (for_traversal.md §3.3): integers,
/// floats of a sampled continuous source, booleans, a mixed numeric
/// list bound as floats, words, the `dyn` tokens of a string wire read
/// bare or as a whole placeholder, the lanes of a float and of an
/// integer vector, a generator call's value, an earlier clause's
/// element, and partitions. Every
/// engine renders the projection the same. The items of a JSON array
/// wire are `json` in a projection, each rendered as the JSON it is.
#[test]
fn a_projection_element_has_the_type_and_value_a_for_element_has() {
    let preamble = "input cycle: u64\n\
        extern words: str = \"a, 2, 3.5, true, -4\"\n\
        a := 7\n\
        vec := str_to_vec_f64(\"[1.5, 2.5]\")\n\
        ivec := str_to_vec_i64(\"[-3, 4]\")\n\
        list := str_to_json(\"[3, 4.5, true, \\\"x\\\"]\")\n\
        cursor rows = range(0, 10) over \"*/4\"\n";
    // (comprehension, hole, element type, the projection's items)
    let cases: &[(&str, &str, &str, &str)] = &[
        ("k in 1..4", "${k}", "u64", "[1],[2],[3]"),
        (
            "k in 0.0..1.0 order halton/3",
            "${k}",
            "f64",
            "[0.5],[0.25],[0.75]",
        ),
        ("k in true, false", "${k}", "bool", "[true],[false]"),
        ("k in [1, 2.5, 3]", "${k}", "f64", "[1.0],[2.5],[3.0]"),
        ("k in load,read", "${k}", "str", "[\"load\"],[\"read\"]"),
        (
            "k in words",
            "${k}",
            "dyn",
            "[\"a\"],[2],[3.5],[true],[-4.0]",
        ),
        (
            "k in {words}",
            "${k}",
            "dyn",
            "[\"a\"],[2],[3.5],[true],[-4.0]",
        ),
        ("k in vec", "${k}", "f64", "[1.5],[2.5]"),
        ("k in ivec", "${k}", "i64", "[-3],[4]"),
        ("k in hash_range(7, 100)", "${k}", "u64", ""),
        // A name an earlier clause binds is that element, not the
        // scope's wire of the name.
        ("a in 1..3, k in a", "${k}", "u64", "[1],[2]"),
        ("a in 1..3, k in {a}", "${k}", "u64", "[1],[2]"),
        ("k in a, a in 1..3", "${k}", "u64", "[7],[7]"),
        (
            "k in partitions(\"*/3\", 30)",
            "${start_of(k)}",
            "ext",
            "[0],[10],[20]",
        ),
        (
            "k in rows.partitions",
            "${end_of(k)}",
            "ext",
            "[3],[5],[8],[10]",
        ),
    ];
    for &(comprehension, hole, ty, items) in cases {
        let tile = format!("{preamble}tile t : json := [@for {comprehension} {{ [{hole}] }}]\n");
        let projected = render(&tile);
        assert_eq!(projection_element_type(&tile), ty, "`{comprehension}`");
        if !items.is_empty() {
            assert_eq!(projected, format!("[{items}]"), "`{comprehension}`");
        }
        for engine in engines() {
            let (for_ty, cells) = for_cells(preamble, comprehension, hole, engine);
            assert_eq!(for_ty, ty, "{engine}: `for {comprehension}`");
            assert_eq!(
                format!("[{}]", cells.join(",")),
                projected,
                "{engine}: `for {comprehension}` against the projection"
            );
        }
    }
    let tile = format!("{preamble}tile t : json := [@for k in list {{ [${{k}}] }}]\n");
    assert_eq!(projection_element_type(&tile), "json");
    assert_eq!(render(&tile), "[[3],[4.5],[true],[\"x\"]]");
}

/// A vector wire reaches a tile on the compiled engines as the vector
/// it is: at a hole, cascaded into a projection body, and as a
/// projection's source.
#[test]
fn a_vector_wire_reaches_a_tile_whole_on_every_engine() {
    let src = "input cycle: u64\nvec := str_to_vec_f64(\"[1.5, 2.5]\")\n\
        tile t : json := {\"hole\": \"${vec}\", \"raw\": ${vec!}, \
        \"body\": [@for k in 1..2 { \"${vec}\" }], \"lanes\": [@for x in vec { ${x} }]}\n";
    assert_eq!(
        render(src),
        "{\"hole\": \"[1.5,2.5]\", \"raw\": [1.5,2.5], \"body\": [\"[1.5,2.5]\"], \"lanes\": [1.5,2.5]}"
    );
}

/// A projection whose generator wire is `None` has no tuples, as a
/// `for` over a name that reads `None` has no activations
/// (comprehension_forms.md §5 V3), on every engine that carries a
/// `None`.
#[test]
fn a_projection_over_a_none_source_renders_nothing() {
    let src = "input cycle: u64\nextern unset: u64\nextern unset_s: str\n\
        tile t : json := {\"a\": [@for k in unset { ${k} }], \"b\": [@for k in unset_s { ${k} }], \
        \"c\": [@for k in {unset} { ${k} }], \"d\": [@for k in default_or(unset, 3) { ${k} }]}\n";
    assert_eq!(
        render_on(src, &none_engines()),
        "{\"a\": [], \"b\": [], \"c\": [], \"d\": [3]}"
    );
}

/// The engines that carry a `None`: every one but pure native, which
/// refuses the read of an extern with no value (engines.md §3.3).
fn none_engines() -> Vec<Engine> {
    engines()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
        .collect()
}

/// A hole whose wire is `None` (polytile.md §4.3): `null` at a JSON
/// value position, under a declared type and under a format too, and
/// empty text under the `text` and `csv` encodings, on every engine
/// that carries a `None`, at the top of a tile and in a projection
/// body.
#[test]
fn a_none_hole_is_null_at_a_json_value_position_and_empty_text_elsewhere() {
    let preamble = "input cycle: u64\nextern unset: u64\nextern unset_s: str\n";
    let members = "\"plain\": ${unset}, \"plain_s\": ${unset_s}, \"typed\": ${unset: str}, \
                   \"fmt\": ${unset | 05}, \"fmt_s\": ${unset_s | >4}, \"prec\": ${unset | .2}, \
                   \"typedfmt\": ${unset: f64 | .2}";
    let nulls = "\"plain\": null, \"plain_s\": null, \"typed\": null, \"fmt\": null, \
                 \"fmt_s\": null, \"prec\": null, \"typedfmt\": null";
    let src = format!(
        "{preamble}tile t : json := {{{members}, \"c\": ${{cycle}}, \"body\": [@for k in 1..2 {{ {{{members}, \"k\": ${{k}}}} }}]}}\n"
    );
    assert_eq!(
        render_on(&src, &none_engines()),
        format!("{{{nulls}, \"c\": 1, \"body\": [{{{nulls}, \"k\": 1}}]}}")
    );
    let src = format!(
        "{preamble}tile t : text := \"[${{unset}}][${{unset_s}}][${{cycle}}]@for k in 1..2 {{[${{unset}}][${{k}}]}}\"\n"
    );
    assert_eq!(render_on(&src, &none_engines()), "[][][1][][1]");
    let src = format!("{preamble}tile t : csv := \"${{unset}},${{unset_s}},${{cycle}}\"\n");
    assert_eq!(render_on(&src, &none_engines()), ",,1");
}

/// The `None` holes polytile.md does not specify (a raw hole, a hole
/// inside a JSON string, and a format outside a JSON value position)
/// are written the same by every engine that carries a `None`,
/// whatever each writes.
#[test]
fn every_engine_writes_an_unspecified_none_hole_the_same() {
    let preamble = "input cycle: u64\nextern unset: u64\nextern unset_s: str\n";
    let json = "\"raw\": ${unset!}, \"raw_s\": ${unset_s!}, \"rawfmt\": ${unset | 05!}, \
                \"rawprec\": ${unset | .2!}, \"in\": \"a${unset}b\", \"in_s\": \"a${unset_s}b\", \
                \"infmt\": \"a${unset | 05}b\", \"inprec\": \"a${unset | .2}b\", \"inraw\": \"a${unset!}b\"";
    let text = "[${unset!}][${unset | 05}][${unset_s | >4}][${unset | .2}][${unset | x}][${unset | 05!}][${unset: str}]";
    for src in [
        format!(
            "{preamble}tile t : text (delims \"${{\" \"}}\") := <<<\n{json} @for k in 1..2 {{ {json} }}\n>>>\n"
        ),
        format!("{preamble}tile t : text := \"{text} @for k in 1..2 {{{text}}}\"\n"),
        format!(
            "{preamble}tile t : csv := \"${{unset!}},${{unset | 05}},${{unset_s | >4}},${{unset | .2}},${{unset | 05!}}\"\n"
        ),
    ] {
        render_on(&src, &none_engines());
    }
    // Under the `json` encoding, where a raw hole leaves the document
    // for its author to keep valid.
    let src = format!(
        "{preamble}tile t : json := {{{json}, \"body\": [@for k in 1..2 {{ {{{json}}} }}]}}\n"
    );
    render_on(&src, &none_engines());
}

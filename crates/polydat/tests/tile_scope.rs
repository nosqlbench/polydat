// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What a tile reads from the scope it is written in, on every engine
//! (polytile.md §5.3, §5.4, §7.2): a wire wherever it is declared, a
//! projection's elements with the types their sources give them, as a
//! `for` statement over the same comprehension binds them, and a hole
//! whose wire is `None`.

use polydat::dsl::CompileOptions;
use polydat::dsl::compile::compile_interpreter_logged;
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
    polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: compile failed: {e}\n{src}"))
}

/// The tile `t` of `src` at cycle 1 on each of `engines`, which must
/// all write the same bytes.
fn render_on(src: &str, engines: &[Engine]) -> String {
    let mut rendered: Option<String> = None;
    for &engine in engines {
        let mut k = compile(src, engine);
        k.put_coordinates(&[1]);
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
        k.put_coordinates(&[1]);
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
    k.put_coordinates(&[1]);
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
    compile_interpreter_logged(src, &CompileOptions::default(), &mut log)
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

/// Every engine that carries a `None`, in every provenance mode it
/// has: the interpreter with its cones off, chosen and forced, and the
/// closure tier under each mode, and the hybrid kernel under each mode
/// it has.
fn none_engines_and_modes() -> Vec<Engine> {
    let modes = [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ];
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    engines.extend(modes.iter().map(|&m| Engine::Closures(m)));
    if cfg!(feature = "jit") {
        // Native has no push-only kernel and refuses `push` by name.
        engines.extend(
            modes
                .iter()
                .filter(|&&m| m != Provenance::Push)
                .map(|&m| Engine::Native(m)),
        );
    }
    engines
}

/// A raw hole whose wire is `None` writes what a hole that is not raw
/// writes there (polytile.md §4.3): `null` at a JSON value position,
/// under a declared type and a format too, in an object, an array and
/// a projection body, and after text that closes the string of an
/// `instring` tile; nothing inside a JSON string, an object key among
/// them, and nothing under the `text` and `csv` encodings. Every engine
/// that carries a `None` writes the same bytes in every provenance
/// mode, and the raw tile writes the bytes of the same tile with every
/// `!` removed.
#[test]
fn a_raw_none_hole_writes_what_an_encoded_one_writes() {
    let preamble = "input cycle: u64\nextern unset: u64\nextern unset_s: str\n";
    let engines = none_engines_and_modes();
    let cases = [
        (
            "tile t : json := {\"v\": ${unset!}, \"s\": \"ab\"}",
            r#"{"v": null, "s": "ab"}"#,
        ),
        (
            "tile t : json := {\"v\": ${unset_s!}, \"typed\": ${unset: str!}, \
             \"fmt\": ${unset | 05!}, \"prec\": ${unset | .2!}, \"tf\": ${unset_s: str | >3!}}",
            r#"{"v": null, "typed": null, "fmt": null, "prec": null, "tf": null}"#,
        ),
        (
            "tile t : json := {\"in\": \"a${unset!}b${unset_s!}c\", \"${unset_s!}\": 1}",
            r#"{"in": "abc", "": 1}"#,
        ),
        (
            "tile t : json := [${unset!}, ${unset_s!}, @for k in 1..3 { ${unset!} }, \
             [@for k in 1..3 { \"x${unset_s!}\" }]]",
            r#"[null, null, null,null, ["x","x"]]"#,
        ),
        (
            "tile t : json (instring) := <<<x\", \"h\": ${unset_s!}, \"i\": \"in ${unset_s!} s\", \
             \"p\": [@for k in 1..3 {\"in ${unset!}\", ${unset!}}]>>>",
            r#"x", "h": null, "i": "in  s", "p": ["in ", null,"in ", null]"#,
        ),
        (
            "tile t : text := \"[${unset!}][${unset_s!}][${cycle}]@for k in 1..2 {[${unset!}]}\"",
            "[][][1][]",
        ),
        ("tile t : csv := \"${unset!},${unset_s!},${cycle}\"", ",,1"),
    ];
    for (tile, want) in cases {
        let raw = format!("{preamble}{tile}\n");
        let encoded = raw.replace("!}", "}");
        let rendered = render_on(&raw, &engines);
        assert_eq!(rendered, want, "{raw}");
        assert_eq!(render_on(&encoded, &engines), rendered, "{encoded}");
        if tile.contains(": json :=") && !tile.contains("instring") {
            serde_json::from_str::<serde_json::Value>(&rendered)
                .unwrap_or_else(|e| panic!("not JSON: {e}: {rendered}"));
        }
    }
}

/// `text` with every hole that reads `unset` or `unset_s` replaced by
/// what a `None` writes there (polytile.md §4.3): `null` where the hole
/// follows `": ` at a value position of a `json` tile, and nothing
/// anywhere else, whatever the hole's type and format.
fn none_holes_written(text: &str, json: bool) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("${unset") {
        let (before, hole) = rest.split_at(at);
        out.push_str(before);
        let end = hole.find('}').expect("a hole closes") + 1;
        if json && out.ends_with("\": ") {
            out.push_str("null");
        }
        rest = &hole[end..];
    }
    out.push_str(rest);
    out
}

/// A format or a declared type never applies to a `None` (polytile.md
/// §4.3): outside a JSON value position a hole that reads `None` writes
/// nothing, so `${unset | 05}` is not `00000`, `${unset | .2}` not
/// `0.00`, `${unset_s | >4}` not four blanks and `${unset: bool}` not
/// `false`, raw or not, at the top of a tile and in a projection body,
/// and every engine that carries a `None` writes the same bytes.
#[test]
fn a_formatted_none_hole_writes_nothing_outside_a_json_value_position() {
    let preamble = "input cycle: u64\nextern unset: u64\nextern unset_s: str\n";
    let json = "\"raw\": ${unset!}, \"raw_s\": ${unset_s!}, \"rawfmt\": ${unset | 05!}, \
                \"rawprec\": ${unset | .2!}, \"in\": \"a${unset}b\", \"in_s\": \"a${unset_s}b\", \
                \"infmt\": \"a${unset | 05}b\", \"inprec\": \"a${unset | .2}b\", \"inraw\": \"a${unset!}b\"";
    let text = "[${unset!}][${unset | 05}][${unset_s | >4}][${unset | .2}][${unset | x}][${unset | 05!}][${unset: str}][${unset: bool}][${unset: f64 | .2}][${unset | 6}]";
    let csv = "${unset!},${unset | 05},${unset_s | >4},${unset | .2},${unset | 05!},${unset: bool}";
    // (tile, json) for each tile, written with `{J}`, `{T}` and `{C}`
    // for the hole runs above.
    let tiles = [
        (
            "tile t : text (delims \"${\" \"}\") := <<<\n{J} @for k in 1..2 { {J} }\n>>>",
            false,
        ),
        ("tile t : text := \"{T} @for k in 1..2 {{T}}\"", false),
        ("tile t : csv := \"{C}\"", false),
        (
            "tile t : json := {{J}, \"body\": [@for k in 1..2 { {{J}} }]}",
            true,
        ),
    ];
    for (tile, is_json) in tiles {
        let with = |j: &str, t: &str, c: &str| {
            format!(
                "{preamble}{}\n",
                tile.replace("{J}", j).replace("{T}", t).replace("{C}", c)
            )
        };
        let src = with(json, text, csv);
        let want = with(
            &none_holes_written(json, is_json),
            &none_holes_written(text, false),
            &none_holes_written(csv, false),
        );
        assert!(!want.contains("${unset"), "{want}");
        let rendered = render_on(&src, &none_engines());
        assert_eq!(
            rendered,
            render_on(&want, &[Engine::Interpreter(JitMode::Off)]),
            "{src}"
        );
        for padding in ["00000", "0.00", "false", "    "] {
            assert!(
                !rendered.contains(padding),
                "a format applied to `None`: {rendered:?}"
            );
        }
    }
}

/// A hole of an `instring` tile stands where its static text leaves the
/// JSON string state, which begins inside a string (polytile.md §4.3):
/// after text that closes the string it is at a value position, where a
/// `None` writes `null`, and in a projection body the state at the
/// directive carries in.
#[test]
fn an_instring_hole_after_a_closed_string_is_at_a_value_position() {
    let src = "input cycle: u64\nextern unset_s: str\ntile t : json (instring) := <<<x\", \"h1\": ${unset_s}, \"h2\": \"in ${unset_s} string\", \"p\": [@for k in 1..3 {\"in ${unset_s}\", ${unset_s}}]>>>\n";
    assert_eq!(
        render_on(src, &none_engines()),
        r#"x", "h1": null, "h2": "in  string", "p": ["in ", null,"in ", null]"#
    );
}

/// What a `json` tile `[<cell>]` in the body of a `for` statement over
/// `comprehension` renders per activation, at cycle 1 on `engine`, or
/// the first activation's error.
fn for_tuples(
    preamble: &str,
    comprehension: &str,
    cell: &str,
    engine: Engine,
) -> Result<Vec<String>, String> {
    let src = format!("{preamble}for {comprehension} {{\n  tile cell : json := [{cell}]\n}}\n");
    let mut k = compile(&src, engine);
    k.put_coordinates(&[1]);
    let mut stream = k
        .traverse(0)
        .unwrap_or_else(|e| panic!("{engine}: `for {comprehension}`: {e}"));
    let mut cells = Vec::new();
    loop {
        match stream.advance() {
            Ok(Some(mut activation)) => activation
                .for_each_cycle(|_, body| cells.push(body.pull("cell").to_display_string())),
            Ok(None) => return Ok(cells),
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// The wires the comprehensions of the tuple tests read: two scalars,
/// two integer vectors, a float vector and a string of tokens.
const TUPLE_PREAMBLE: &str = "input cycle: u64\n\
    a := cycle + 5\n\
    b := cycle + 50\n\
    xs := str_to_vec_i64(\"[1, 2]\")\n\
    ys := str_to_vec_i64(\"[7, 8, 9]\")\n\
    fs := str_to_vec_f64(\"[0.5, 1.5]\")\n\
    extern words: str = \"3, 4\"\n";

/// A projection's tuples are the tuples a `for` statement over the same
/// comprehension yields, on every engine (polytile.md §5.4): a clause
/// whose source is a wire of the scope reads its own wire wherever it
/// stands, so the arms of a union, which bind the same names, two
/// clauses of one product, and a name repeated in one arm each read
/// the wire written for them.
#[test]
fn a_projection_yields_the_tuples_a_for_yields_on_every_engine() {
    // (comprehension, the cell each tuple renders)
    let cases: &[(&str, &str)] = &[
        // The lead: a union over two scalar wires.
        ("[ for x in a, for x in b ]", "${x}"),
        // A union over two vector wires, and with the arms as
        // placeholders.
        ("[ for k in xs, for k in ys ]", "${k}"),
        ("[ for k in {xs}, for k in {ys} ]", "${k}"),
        // A union of two generator calls, and of a generator call
        // with a wire. A `for` takes a generator call whose arguments
        // are constants.
        (
            "[ for k in hash_range(7, 100), for k in hash_range(8, 100) ]",
            "${k}",
        ),
        ("[ for k in hash_range(7, 100), for k in a ]", "${k}"),
        // A union of three arms, a literal one between two wires.
        ("[ for k in a, for k in 1..3, for k in b ]", "${k}"),
        // A union whose second arm's values the first arm's element
        // type takes: `u64` values in an `i64` element.
        ("[ for k in xs, for k in 0..2 ]", "${k}"),
        // A union whose arms are products over wires.
        ("[ for k in xs, j in a, for k in ys, j in b ]", "${k}, ${j}"),
        // A union under a filter and under an order.
        ("[ for k in xs, for k in ys ] where {k} > 1", "${k}"),
        ("[ for k in xs, for k in ys ] order lex/3", "${k}"),
        // A product with two generator clauses, and with three.
        ("p in xs, q in ys", "${p}, ${q}"),
        ("p in a, q in b, r in xs", "${p}, ${q}, ${r}"),
        // Repeated names, which make a union of the runs they start,
        // each clause its own wire.
        ("k in a, j in 1..3, k in b, j in 5..7", "${k}, ${j}"),
        ("k in a, j in xs, k in b, j in ys", "${k}, ${j}"),
        // A clause that reads an earlier clause's element, beside one
        // that reads the scope.
        ("p in 1..3, q in p, r in fs", "${p}, ${q}, ${r}"),
        // Tokens of a string beside a vector.
        ("[ for k in words, for k in fs ]", "${k}"),
        // A zip of two ranges beside a generator clause.
        ("(p, q) in (0..3, 5..8), r in xs", "${p}, ${q}, ${r}"),
    ];
    for &(comprehension, cell) in cases {
        let tile =
            format!("{TUPLE_PREAMBLE}tile t : json := [@for {comprehension} {{ [{cell}] }}]\n");
        let projected = render(&tile);
        for engine in engines() {
            let tuples = for_tuples(TUPLE_PREAMBLE, comprehension, cell, engine)
                .unwrap_or_else(|e| panic!("{engine}: `for {comprehension}`: {e}"));
            assert_eq!(
                format!("[{}]", tuples.join(",")),
                projected,
                "{engine}: `for {comprehension}` against the projection"
            );
        }
    }
    // The lead's bytes at cycle 1, and the vector union's.
    let lead = format!("{TUPLE_PREAMBLE}tile t := \"@for [for x in a, for x in b] {{${{x}} }}\"\n");
    assert_eq!(render(&lead), "651");
    let vectors = format!(
        "{TUPLE_PREAMBLE}tile t : json := [ @for [ for k in xs, for k in ys ] {{ ${{k}} }} ]\n"
    );
    assert_eq!(render(&vectors), "[ 1,2,7,8,9 ]");
}

/// A projection nested in a projection body reads its own wires by
/// clause too, one and two levels down, on every engine.
#[test]
fn a_nested_projection_over_a_union_reads_each_arm_s_wire() {
    let src = format!(
        "{TUPLE_PREAMBLE}tile t : json := [ @for p in xs {{ [ @for [ for k in xs, for k in ys ] {{ \"${{p}}-${{k}}\" }} ] }} ]\n"
    );
    assert_eq!(
        render(&src),
        "[ [ \"1-1\",\"1-2\",\"1-7\",\"1-8\",\"1-9\" ],[ \"2-1\",\"2-2\",\"2-7\",\"2-8\",\"2-9\" ] ]"
    );
    let src = format!(
        "{TUPLE_PREAMBLE}tile t : json := [ @for p in 1..2 {{ [ @for q in xs {{ [ @for [ for k in {{a}}, for k in {{b}} ] {{ ${{k}} }} ] }} ] }} ]\n"
    );
    assert_eq!(render(&src), "[ [ [ 6,51 ],[ 6,51 ] ] ]");
}

/// A union an arm of which yields values the element's type never takes
/// is refused at build on every engine, naming the element, both types
/// and the arm, since a `for` over it fails every activation of that
/// arm; a union whose arm yields values typed as they are read binds
/// each tuple as a `for` binds each activation, and a token the
/// element does not take fails the tile with the error that activation
/// gets.
#[test]
fn a_union_whose_arms_yield_different_types_is_bound_as_a_for_binds_it() {
    let preamble = "input cycle: u64\nivec := str_to_vec_i64(\"[7, 8]\")\n";
    for (comprehension, element, first, arm, second) in [
        ("[ for k in 0..2, for k in ivec ]", "k", "u64", 2, "i64"),
        ("[ for k in 0..2, for k in 0.5, 1.5 ]", "k", "u64", 2, "f64"),
        (
            "[ for k in load, read, for k in 1..3 ]",
            "k",
            "str",
            2,
            "u64",
        ),
        (
            "[ for k in 0..2, for k in 3..4, for k in true ]",
            "k",
            "u64",
            3,
            "bool",
        ),
    ] {
        // What `for` does with it: every activation of the arm fails.
        let failed = for_tuples(preamble, comprehension, "${k}", engines()[0])
            .expect_err("the `for` fails an activation");
        assert!(
            failed.contains("type mismatch writing to slot 'k'"),
            "{failed}"
        );
        let tile = format!("{preamble}tile t : json := [ @for {comprehension} {{ ${{k}} }} ]\n");
        let want = format!(
            "element '{element}' is {first}, the type the union's first arm gives it, and arm {arm} yields {second} values"
        );
        for engine in engines() {
            match polydat::dsl::compile(&tile, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: `{comprehension}` compiled"),
                Err(e) => {
                    let e = e.to_string();
                    assert!(e.contains("tile 't'") && e.contains(&want), "{engine}: {e}");
                }
            }
        }
    }
    // Tokens are typed as they are read: numbers an integer element
    // takes render as `for` binds them, and a word fails the tile as
    // it fails the `for`'s activation.
    let numbers = "input cycle: u64\nextern words: str = \"3, 4\"\n";
    let comprehension = "[ for k in 0..2, for k in words ]";
    let tile = format!("{numbers}tile t : json := [@for {comprehension} {{ [${{k}}] }}]\n");
    let projected = render(&tile);
    assert_eq!(projected, "[[0],[1],[3],[4]]");
    for engine in engines() {
        let tuples = for_tuples(numbers, comprehension, "${k}", engine).unwrap();
        assert_eq!(format!("[{}]", tuples.join(",")), projected, "{engine}");
    }
    let word = "input cycle: u64\nextern words: str = \"3, x\"\n";
    let failed = for_tuples(word, comprehension, "${k}", engines()[0]).unwrap_err();
    let mismatch = "type mismatch writing to slot 'k': expected U64, got Str";
    assert!(failed.contains(mismatch), "{failed}");
    // The extern is read per render, so the tuple fails the render, the
    // way any node's failure does.
    let tile = format!("{word}tile t : json := [ @for {comprehension} {{ ${{k}} }} ]\n");
    for engine in engines() {
        let mut k = compile(&tile, engine);
        k.put_coordinates(&[1]);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("t")))
            .expect_err("the word is not bound");
        let text = failed
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| failed.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(text.contains(mismatch), "{engine}: {text}");
    }
}

/// The tile `t` of `src` at each of `cycles`, joined by `|`, the same
/// on every engine.
fn render_cycles(src: &str, cycles: &[u64]) -> String {
    let mut rendered: Option<String> = None;
    for engine in engines() {
        let mut k = compile(src, engine);
        let text = cycles
            .iter()
            .map(|&c| {
                k.put_coordinates(&[c]);
                k.pull("t").to_display_string()
            })
            .collect::<Vec<_>>()
            .join("|");
        match &rendered {
            None => rendered = Some(text),
            Some(first) => assert_eq!(&text, first, "{engine}\n{src}"),
        }
    }
    rendered.expect("at least one engine")
}

/// A projection whose source has a `{name}` placeholder in it, a range
/// over a computed bound, reads the wire it names, as a `for` over the
/// same source does (polytile.md §2.2): an extern, a `const`, and a
/// per-cycle wire, written before the tile or after it, on every engine.
#[test]
fn a_projection_over_a_range_with_a_placeholder_bound_reads_the_wire() {
    assert_eq!(
        render("input cycle: u64\nextern n: u64 = 3\ntile t := \"@for k in 0..{n} {${k},}\"\n"),
        "0,1,2,"
    );
    assert_eq!(
        render("input cycle: u64\ntile t := \"@for k in 1..={m} {${k};}\"\nconst m := 2\n"),
        "1;2;"
    );
    assert_eq!(
        render_cycles(
            "input cycle: u64\nm := cycle % 4\ntile t := \"@for k in 0..{m} {${k}.}\"\n",
            &[0, 1, 3]
        ),
        "|0.|0.1.2."
    );
}

/// A projection over a composed name reads the wire the name composes
/// to, as a `for` over the same source does (polytile.md §5.4): its
/// leaves and every wire it can spell are read per render, written
/// before the tile or after it, at the top level and in a nested
/// projection, on every engine.
#[test]
fn a_projection_over_a_composed_name_reads_the_wire_it_spells() {
    let wires = "b := mod(cycle, 2) + 1\na_1 := cycle + 100\na_2 := cycle + 200\n";
    for (tile, want) in [
        ("tile t := \"@for k in {a_{b}} {${k}}\"\n", "100|201|102"),
        (
            "tile t : json := [@for k in {a_{b}} {${k}}]\n",
            "[100]|[201]|[102]",
        ),
        (
            "tile t : json := [@for j in 1..3 { [@for k in {a_{b}} {\"${k}-${j}\"}] }]\n",
            "[[\"100-1\"],[\"100-2\"]]|[[\"201-1\"],[\"201-2\"]]|[[\"102-1\"],[\"102-2\"]]",
        ),
        (
            "tile t : json := {\"s\": \"@for k in {a_{b}} {${k}}\"}\n",
            "{\"s\": \"100\"}|{\"s\": \"201\"}|{\"s\": \"102\"}",
        ),
    ] {
        let before = format!("input cycle: u64\n{wires}{tile}");
        let after = format!("input cycle: u64\n{tile}{wires}");
        assert_eq!(render_cycles(&before, &[0, 1, 2]), want, "{tile}");
        assert_eq!(render_cycles(&after, &[0, 1, 2]), want, "{tile}");
    }
    // A composition that spells no wire of the scope yields nothing.
    let none = "input cycle: u64\nb := 7\na_1 := 1\ntile t := \"[@for k in {a_{b}} {${k}}]\"\n";
    assert_eq!(render_cycles(none, &[0, 1]), "[]|[]");
    // A predicate sees only the comprehension's elements, so a
    // composed name in one, which names a wire outside it, is refused.
    let refused =
        "input cycle: u64\na_1 := 1\ntile t := \"@for k in 1..3 where {a_{k}} > 0 {${k}}\"\n";
    let e = polydat::dsl::compile(
        refused,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .err()
    .expect("refused")
    .to_string();
    assert!(e.contains("tile 't'") && e.contains("{a_{k}}"), "{e}");
}

/// A projection whose comprehension reads no wire of the scope is
/// evaluated once and renders the same bytes at every render on every
/// engine: a filtered range, and a filtered list of quoted strings,
/// whose predicates' placeholders name only their elements
/// (polytile.md §7.1).
#[test]
fn a_projection_that_reads_nothing_renders_the_same_on_every_engine() {
    let src = "input cycle: u64\ntile t : json := [@for k in 0..2000 where {k} > 1996 { [${k}, ${cycle}] }, @for w in [\"it's\", 'a \\'q\\'', \"x\"] where {w} != \"x\" {\"${w}\"}]\n";
    assert_eq!(
        render_cycles(src, &[0, 1]),
        "[[1997, 0],[1998, 0],[1999, 0], \"it's\",\"a 'q'\"]|[[1997, 1],[1998, 1],[1999, 1], \"it's\",\"a 'q'\"]"
    );
}

/// A directive header reads a quoted string with an escaped quote by
/// the expression grammar's rule, and inside a JSON string the header
/// is JSON string text, unescaped one level first (polytile.md §2.2),
/// on every engine.
#[test]
fn a_directive_header_holds_an_escaped_quote_on_every_engine() {
    for (tile, want) in [
        (
            r#"tile t := <<<@for k in ['it\'s', "a \"q\""] sep "|" {${k}}>>>"#,
            r#"it's|a "q""#,
        ),
        (
            r#"tile t : json := [@for k in ['it\'s', "a \"q\""] {${k}}]"#,
            r#"["it's","a \"q\""]"#,
        ),
        (
            r#"tile t : json := {"s": "@for k in ['it\\'s', \"a \\\"q\\\"\"] sep \"|\" {${k}}"}"#,
            r#"{"s": "it's|a \"q\""}"#,
        ),
        (
            r#"tile t : json := {"s": "@if x == \"y\" {yes} @else {no}"}"#,
            r#"{"s": "yes"}"#,
        ),
    ] {
        let src = format!("input cycle: u64\nx := \"y\"\n{tile}\n");
        assert_eq!(render(&src), want, "{tile}");
    }
}

/// A JSON string is its text wherever a tile writes text, through a
/// declaration `: str` as much as in a text position, and every other
/// JSON value is serialized (polytile.md §4.3, type_system.md §3).
#[test]
fn a_json_string_is_its_text_in_every_text_position_on_every_engine() {
    let src = "input cycle: u64\nj := str_to_json(\"\\\"a\\\\\\\"b\\\"\")\no := json_array(1, \"x\")\ns := j as str\n";
    let json = format!(
        "{src}tile t : json := {{\"a\": ${{j: str}}, \"b\": \"${{j}}\", \"c\": ${{j}}, \"d\": ${{o: str}}, \"e\": \"${{o}}\"}}\n"
    );
    assert_eq!(
        render(&json),
        r#"{"a": "a\"b", "b": "a\"b", "c": "a\"b", "d": "[1,\"x\"]", "e": "[1,\"x\"]"}"#
    );
    let text = format!("{src}tile t := \"${{j}}|${{j: str}}|${{s}}|${{o}}|${{o: str}}\"\n");
    assert_eq!(render(&text), r#"a"b|a"b|a"b|[1,"x"]|[1,"x"]"#);
}

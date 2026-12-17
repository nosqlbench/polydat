// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The `polydat` binary's run loop: only coordinate inputs advance per
//! cycle, so an input fixed by a `name=value` argument keeps its value,
//! and emitted rows carry typed values.

use std::process::Command;

fn write_temp(name: &str, contents: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "polydat-binary-run-{}-{}",
        std::process::id(),
        name
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("program.polydat");
    std::fs::write(&path, contents).unwrap();
    path
}

fn run_binary(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_polydat"))
        .args(args)
        .output()
        .expect("polydat binary runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn rows(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|l| !l.starts_with("DBG"))
        .map(str::to_string)
        .collect()
}

/// A run that keeps some outputs pulls those, and none the compile
/// dropped: `--keep t` over a program whose `xs` only `t` reads runs,
/// with or without `--emit`.
#[test]
fn a_kept_run_pulls_only_the_kept_outputs() {
    let path = write_temp(
        "keep",
        "input cycle: u64\nxs := [1.5, 2.5]\ntile t := \"@for x in xs {${x} }\"\nn := cycle + 1\n",
    );
    let file = path.to_str().unwrap();
    let (ok, _, stderr) = run_binary(&["run", file, "--cycles", "1", "--keep", "t", "-q"]);
    assert!(ok, "{stderr}");
    let (ok, stdout, stderr) = run_binary(&[
        "run", file, "--cycles", "1", "--keep", "t", "--emit", "map", "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), vec!["t=1.52.5"], "{stdout}");
}

#[test]
fn an_assigned_input_keeps_its_value_across_cycles() {
    let path = write_temp("assign", "input cycle: u64\nn := cycle * 2\n");
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "3",
        "--emit",
        "map",
        "--emit-outputs",
        "cycle,n",
        "-q",
        "cycle=3",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), vec!["cycle=3 n=6"; 3], "{stdout}");
    // Unassigned, the coordinate advances.
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "3",
        "--emit",
        "map",
        "--emit-outputs",
        "cycle,n",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(
        rows(&stdout),
        vec!["cycle=0 n=0", "cycle=1 n=2", "cycle=2 n=4"],
        "{stdout}"
    );
}

/// A record's name in `--emit-outputs` selects each of its members, in
/// the order the record has them, beside the outputs named alone; a
/// name that is neither an output nor a record is refused.
#[test]
fn a_record_name_selects_its_members() {
    let path = write_temp(
        "record_select",
        "input cycle: u64\n\
         pair(a: u64, b: u64) -> (a: u64, b: u64) := {\n    a := a\n    b := b\n}\n\
         p := pair(cycle, cycle * 2)\n\
         q := cycle + 1\n",
    );
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "2",
        "--emit",
        "map",
        "--emit-outputs",
        "q,p",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(
        rows(&stdout),
        vec!["q=1 p.a=0 p.b=0", "q=2 p.a=1 p.b=2"],
        "{stdout}"
    );
    let (ok, _, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "1",
        "--emit-outputs",
        "r",
        "-q",
    ]);
    assert!(!ok);
    assert!(
        stderr.contains("no output named 'r'; declared outputs: p.a, p.b, q"),
        "{stderr}"
    );
}

#[test]
fn jsonl_rows_carry_typed_values() {
    let path = write_temp(
        "jsonl",
        "input cycle: u64\nf := to_f64(cycle) / 2.0\ns := \"x{cycle}\"\nb := u64_gt(cycle, 0)\n",
    );
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "2",
        "--emit",
        "jsonl",
        "--emit-outputs",
        "cycle,f,s,b",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    let rows = rows(&stdout);
    assert_eq!(rows.len(), 2, "{stdout}");
    let second: serde_json::Value = serde_json::from_str(&rows[1]).unwrap();
    assert_eq!(second["cycle"], 1);
    assert_eq!(second["f"], 0.5);
    assert_eq!(second["s"], "x1");
    assert_eq!(second["b"], true);
}

/// A JSONL row is JSON whatever the floats in it: NaN and the
/// infinities, which JSON has no number for, are `null`, alone, in a
/// list, in a JSON value built from them and in a JSON tile, and `-0.0`
/// and a finite float are their numbers, on every engine
/// (type_system.md §3.4).
#[test]
fn a_negated_zero_is_emitted_as_negative_zero_on_every_engine() {
    let path = write_temp(
        "negated-zero",
        "input cycle: u64\nextern x: f64 = 0.0\nz := -0.0\nn := -x\nf := -4.0\n",
    );
    let mut engines = vec!["interpreter", "closures"];
    if cfg!(feature = "jit") {
        engines.extend(["native", "pure-native"]);
    }
    for engine in engines {
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            path.to_str().unwrap(),
            "--cycles",
            "1",
            "--emit",
            "jsonl",
            "--emit-outputs",
            "z,n,f",
            "--engine",
            engine,
            "-q",
        ]);
        assert!(ok, "{engine}: {stderr}");
        let rows = rows(&stdout);
        assert_eq!(
            rows,
            vec![r#"{"z":-0.0,"n":-0.0,"f":-4.0}"#.to_string()],
            "{engine}"
        );
    }
}

#[test]
fn a_jsonl_row_writes_a_non_finite_float_as_null() {
    let path = write_temp(
        "jsonl-floats",
        "input cycle: u64\nextern x: f64\n\
         v := vec_scale_f64(str_to_vec_f64(\"[1.0, -1.0, 2.0]\"), x)\n\
         j := to_json(x)\n\
         tile t : json := {\"x\": ${x}, \"v\": ${v}}\n",
    );
    let number = |f: f64| {
        serde_json::Number::from_f64(f).map_or(serde_json::Value::Null, serde_json::Value::Number)
    };
    let mut engines = vec!["interpreter", "closures"];
    if cfg!(feature = "jit") {
        engines.extend(["native", "pure-native"]);
    }
    for (spelled, x) in [
        ("nan", f64::NAN),
        ("inf", f64::INFINITY),
        ("-inf", f64::NEG_INFINITY),
        ("-0.0", -0.0),
        ("1.5", 1.5),
    ] {
        let list: Vec<serde_json::Value> = [1.0, -1.0, 2.0].iter().map(|e| number(e * x)).collect();
        for engine in &engines {
            let assign = format!("x={spelled}");
            let (ok, stdout, stderr) = run_binary(&[
                "run",
                path.to_str().unwrap(),
                &assign,
                "--cycles",
                "1",
                "--emit",
                "jsonl",
                "--emit-outputs",
                "x,v,j,t",
                "--engine",
                engine,
                "-q",
            ]);
            assert!(ok, "{engine} x={spelled}: {stderr}");
            let rows = rows(&stdout);
            assert_eq!(rows.len(), 1, "{engine} x={spelled}: {stdout}");
            let row: serde_json::Value = serde_json::from_str(&rows[0])
                .unwrap_or_else(|e| panic!("{engine} x={spelled}: not JSON: {e}: {}", rows[0]));
            let at = |what: &str| format!("{engine} x={spelled}: {what} in {}", rows[0]);
            assert_eq!(row["x"], number(x), "{}", at("x"));
            assert_eq!(
                row["v"],
                serde_json::Value::Array(list.clone()),
                "{}",
                at("v")
            );
            assert_eq!(row["j"], number(x), "{}", at("j"));
            let tile = row["t"].as_str().unwrap_or_else(|| panic!("{}", at("t")));
            let doc: serde_json::Value = serde_json::from_str(tile)
                .unwrap_or_else(|e| panic!("{}: the tile is not JSON: {e}", at("t")));
            assert_eq!(doc["x"], number(x), "{}", at("the tile's x"));
            assert_eq!(
                doc["v"],
                serde_json::Value::Array(list.clone()),
                "{}",
                at("the tile's v")
            );
            if x == 0.0 {
                assert!(rows[0].contains("\"x\":-0.0"), "{}", at("-0.0's sign"));
            }
        }
    }
}

#[test]
fn every_engine_emits_the_same_rows() {
    let path = write_temp(
        "engines",
        "input cycle: u64\ncursor q = range(0, 100) over \"*/2\"\nh := hash(cycle)\nf := to_f64(mod(h, 1000)) / 4.0\ns := \"row-{h}\"\nn := mod_in(cycle, q.cursor)\ntile t : json := {\"s\": ${s}, \"f\": ${f | .1}}\n",
    );
    let run = |engine: &str| {
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            path.to_str().unwrap(),
            "--cycles",
            "4",
            "--partition",
            "1",
            "--emit",
            "map",
            "--emit-outputs",
            "cycle,f,s,n,t",
            "--engine",
            engine,
            "-q",
        ]);
        assert!(ok, "{engine}: {stderr}");
        rows(&stdout)
    };
    // The interpreter is the reference every other engine is checked
    // against, so it is the baseline here as it is everywhere else.
    let want = run("interpreter");
    assert_eq!(want.len(), 4, "{want:?}");
    assert!(want[0].contains("n=50 "), "{want:?}");
    assert_eq!(run("auto"), want);
    assert_eq!(run("closures"), want);
    if cfg!(feature = "jit") {
        assert_eq!(run("native"), want);
        assert_eq!(run("pure-native"), want);
    }
    // The interpreter with its cones off, and a compiled engine in a
    // named provenance mode, by their own flags.
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "4",
        "--partition",
        "1",
        "--emit",
        "map",
        "--emit-outputs",
        "cycle,f,s,n,t",
        "--engine",
        "interpreter",
        "--cones",
        "off",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), want);
    // And with every eligible node fused. Only `--cones` sets the cone
    // mode; the engine flag does not carry it, so this is the only
    // spelling that reaches it.
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "4",
        "--partition",
        "1",
        "--emit",
        "map",
        "--emit-outputs",
        "cycle,f,s,n,t",
        "--engine",
        "interpreter",
        "--cones",
        "force",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), want);
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "4",
        "--partition",
        "1",
        "--emit",
        "map",
        "--emit-outputs",
        "cycle,f,s,n,t",
        "--engine",
        "closures",
        "--provenance",
        "raw",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), want);
}

/// A `for` body whose only statement is a tile emits the tile's text
/// in every format, on every engine, and a body that also binds a value
/// emits both, in the body's order; a program with nothing to emit
/// emits empty rows rather than failing to parse its own row.
#[test]
fn a_for_body_of_only_a_tile_emits_the_tile() {
    let path = write_temp(
        "tile_body",
        "input cycle: u64\nfor k in 1..3 {\n    tile t := \"row ${k}\"\n}\n",
    );
    let file = path.to_str().unwrap();
    for engine in ["interpreter", "closures", "native", "pure-native"] {
        if !cfg!(feature = "jit") && engine.ends_with("native") {
            continue;
        }
        for (emit, expected) in [
            ("jsonl", vec![r#"{"t":"row 1"}"#, r#"{"t":"row 2"}"#]),
            ("map", vec!["t=row 1", "t=row 2"]),
            ("csv", vec!["t", "row 1", "row 2"]),
            ("tile:t", vec!["row 1", "row 2"]),
        ] {
            let (ok, stdout, stderr) = run_binary(&[
                "run", file, "--cycles", "1", "--engine", engine, "--emit", emit, "-q",
            ]);
            assert!(ok, "{engine} {emit}: {stderr}");
            assert_eq!(rows(&stdout), expected, "{engine} {emit}");
        }
    }
    let both = write_temp(
        "tile_and_binding_body",
        "input cycle: u64\nfor k in 1..3 {\n    tile t := \"row ${k}\"\n    x := k\n}\n",
    );
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        both.to_str().unwrap(),
        "--cycles",
        "1",
        "--emit",
        "jsonl",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(
        rows(&stdout),
        vec![r#"{"t":"row 1","x":1}"#, r#"{"t":"row 2","x":2}"#]
    );
    let empty = write_temp("no_outputs", "input cycle: u64\n");
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        empty.to_str().unwrap(),
        "--cycles",
        "2",
        "--emit",
        "jsonl",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), vec!["{}", "{}"]);
}

/// A name a comprehension reads that nothing binds is refused with
/// `--strict` and without it, naming the name.
#[test]
fn check_refuses_an_unbound_name_with_or_without_the_strict_flag() {
    let path = write_temp(
        "strict",
        "input cycle: u64\nfor k in 1..4 where {k} > {zz} {\n    s := u64_add(k, 1)\n}\n",
    );
    for flags in [&[][..], &["--strict"][..]] {
        let mut args = vec!["check", path.to_str().unwrap()];
        args.extend_from_slice(flags);
        let (ok, stdout, stderr) = run_binary(&args);
        assert!(!ok, "{flags:?}: {stdout}");
        assert!(
            stderr.contains("V3:") && stderr.contains("`zz`"),
            "{flags:?}: {stderr}"
        );
    }
}

#[test]
fn stats_and_timing_name_the_run_engine() {
    let path = write_temp(
        "plan",
        "input cycle: u64\nh := hash(cycle)\ns := \"x{h}\"\n",
    );
    let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap(), "--stats"]);
    assert!(ok, "{stderr}");
    let line = stdout
        .lines()
        .find(|l| l.starts_with("run engine"))
        .unwrap_or_else(|| panic!("{stdout}"));
    // The binary under test carries its own feature set, so either
    // compiled engine may answer; both name the engine and its plan.
    let native = line.contains("native (") && line.contains("native segment(s)");
    let closures = line.contains("closures (") && line.contains("closure step(s)");
    assert!(native || closures, "{line}");
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "2",
        "--timing",
        "--report",
        "json",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(report["cycles"], 2);
    assert!(report["engine"].is_string(), "{report}");
    assert!(report["plan"]["native_segments"].is_number(), "{report}");
    let (ok, stdout, _) = run_binary(&[
        "check",
        path.to_str().unwrap(),
        "--stats",
        "--report",
        "json",
    ]);
    assert!(ok);
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    assert!(report["stats"]["run_engine"].is_string(), "{report}");
    // Where the run engine placed the nodes: every node is counted in
    // one place, and the graph's size is the program's on any engine.
    let stats = &report["stats"];
    let placed = ["native_nodes", "closure_nodes", "interpreted_nodes"]
        .iter()
        .map(|k| {
            stats["placement"][k]
                .as_u64()
                .unwrap_or_else(|| panic!("{report}"))
        })
        .sum::<u64>();
    assert_eq!(Some(placed), stats["nodes"].as_u64(), "{report}");
    assert!(stats["placement"]["not_native"].is_object(), "{report}");
    assert!(stats.get("engine_nodes").is_none(), "{report}");
    let sizes = |args: &[&str]| {
        let mut all = vec![
            "check",
            path.to_str().unwrap(),
            "--stats",
            "--report",
            "json",
        ];
        all.extend_from_slice(args);
        let (ok, stdout, stderr) = run_binary(&all);
        assert!(ok, "{args:?}: {stderr}");
        let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
        (
            report["stats"]["nodes"].as_u64(),
            report["stats"]["wires"].as_u64(),
        )
    };
    let reference = sizes(&["--engine", "interpreter", "--cones", "off"]);
    assert!(reference.0.is_some() && reference.1.is_some());
    for engine in ["interpreter", "closures", "native"] {
        assert_eq!(sizes(&["--engine", engine]), reference, "{engine}");
    }
    // The text form says the same, and no longer counts nodes by the
    // form they could compile to.
    let (ok, stdout, _) = run_binary(&[
        "check",
        path.to_str().unwrap(),
        "--stats",
        "--engine",
        "closures",
    ]);
    assert!(ok);
    assert!(
        stdout.contains("in closure steps")
            && stdout.contains("the engine builds no native code")
            && !stdout.contains("P1 nodes"),
        "{stdout}"
    );
}

/// `explain … engines` describes the engine a run drives: its own
/// regions, in its own terms, and the region that produces each
/// output. The interpreter's placement follows as a named comparison
/// when the run engine is another, and is absent when it is the
/// interpreter.
#[test]
fn explain_engines_describes_the_run_engine() {
    let path = write_temp(
        "regions",
        "input x: u64\nextern e: u64 = 9\na := hash(x)\nc := add(a, 1)\ns := default_or(e, c)\nb := hash(c + s)\n",
    );
    let explain = |engine: &str| {
        let (ok, stdout, stderr) = run_binary(&[
            "explain",
            path.to_str().unwrap(),
            "--engine",
            engine,
            "engines",
        ]);
        assert!(ok, "{engine}: {stderr}");
        stdout
    };
    // The lines of the run engine's own listing: from the line that
    // names it to the line that starts the outputs.
    let own = |stdout: &str| -> Vec<String> {
        stdout
            .lines()
            .skip_while(|l| !l.starts_with("A run drives"))
            .skip(1)
            .take_while(|l| l.starts_with("  ["))
            .map(str::to_string)
            .collect()
    };

    let closures = explain("closures");
    assert!(
        closures.contains("A run drives the closures (") && closures.contains("7 closure step(s)"),
        "{closures}"
    );
    let regions = own(&closures);
    assert_eq!(regions.len(), 7, "{closures}");
    for line in &regions {
        assert!(
            line.contains("closure step") && line.contains("the engine builds no native code"),
            "{line}"
        );
    }
    assert!(
        regions.iter().any(|l| l.contains("s = default_or")),
        "{closures}"
    );
    assert!(
        closures.contains("For comparison, the interpreter"),
        "{closures}"
    );
    // Each output the program names is given the region of the run
    // engine: the six it binds and reads, and not `c + s`, the part of
    // `b`'s expression the compiler made a node of.
    let outputs: Vec<&str> = closures
        .lines()
        .skip_while(|l| !l.starts_with("The region that produces each output"))
        .skip(1)
        .take_while(|l| l.starts_with("  ") && !l.starts_with("  ["))
        .collect();
    assert_eq!(outputs.len(), 6, "{closures}");
    assert!(!outputs.iter().any(|l| l.contains("__anon_")), "{closures}");
    assert!(
        outputs.iter().all(|l| l.ends_with("closure step")),
        "{closures}"
    );

    let interpreter = explain("interpreter");
    assert!(
        interpreter.contains("A run drives the interpreter"),
        "{interpreter}"
    );
    assert!(!interpreter.contains("For comparison"), "{interpreter}");
    let regions = own(&interpreter);
    // The kind is the column after the region's index.
    let kind = |line: &str| {
        line.split_once("] ")
            .map_or("", |(_, rest)| rest)
            .to_string()
    };
    assert!(!regions.is_empty(), "{interpreter}");
    for line in &regions {
        let kind = kind(line);
        if kind.starts_with("interpreted node") {
            // Every node outside a native segment says why.
            assert!(line.trim_end().ends_with(')'), "{line}");
        } else {
            assert!(kind.starts_with("native segment"), "{line}");
        }
    }
}

/// A `for` over a list that mixes an integer with floats activates for
/// every value: the element is `f64` and the integer is bound as one
/// (for_traversal.md §3.3).
#[test]
fn a_for_over_an_integer_among_floats_activates_for_each() {
    let path = write_temp(
        "widen",
        "input cycle: u64\nfor k in [1, 2.5] {\n  z := k\n}\n",
    );
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    assert!(ok, "{stderr}");
    let all = format!("{stdout}{stderr}");
    assert!(!all.contains("type mismatch"), "{all}");
    assert!(all.contains("z=1.0") && all.contains("z=2.5"), "{all}");
}

/// A `for` over one name of the enclosing scope, written bare or as a
/// placeholder, types its element from that name's wire: both forms
/// activate with the value, for an integer, a float and a boolean, and
/// a string of words stays text under a placeholder.
#[test]
fn a_for_over_a_reference_types_its_element_from_the_wire() {
    for (declaration, source, expected) in [
        ("extern n: u64 = 7", "{n}", "z=7"),
        ("extern n: u64 = 7", "n", "z=7"),
        ("extern f: f64 = 2.5", "{f}", "z=2.5"),
        ("extern f: f64 = 2.5", "f", "z=2.5"),
        ("extern b: bool = true", "{b}", "z=true"),
        ("extern b: bool = true", "b", "z=true"),
        ("extern v: str = \"abc\"", "{v}", "z=abc"),
        // A string yields its tokens, typed as they are read, so its
        // element is `dyn`: words and numbers both bind, under either
        // form.
        ("extern v: str = \"abc\"", "v", "z=abc"),
        ("extern v: str = \"1, 2\"", "{v}", "z=2"),
        ("extern v: str = \"1, 2\"", "v", "z=2"),
        ("extern v: str = \"a, 2, 1.5\"", "v", "z=1.5"),
    ] {
        let path = write_temp(
            "reference",
            &format!("input cycle: u64\n{declaration}\nfor s in {source} {{\n  z := s\n}}\n"),
        );
        let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
        let all = format!("{stdout}{stderr}");
        assert!(ok, "{declaration}; for s in {source}: {all}");
        assert!(
            all.contains(expected) && !all.contains("type mismatch"),
            "{declaration}; for s in {source}: {all}"
        );
    }
}

/// A `dyn` element is read at the type its reader needs: a token that
/// is a number is added to.
#[test]
fn a_dyn_element_converts_for_its_reader() {
    let path = write_temp(
        "dyn_element",
        "input cycle: u64\nextern v: str = \"1, 2\"\nfor s in v {\n  z := add(s, 1)\n}\n",
    );
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    let all = format!("{stdout}{stderr}");
    assert!(ok && !all.contains("type mismatch"), "{all}");
    assert!(all.contains("z=2") && all.contains("z=3"), "{all}");
}

/// A `for` statement takes a composed name: its header holds the
/// nested placeholder, and the traversal reads the wire the name
/// composes to for each earlier element, as a host's evaluation does.
#[test]
fn a_for_over_a_composed_name_reads_the_wire_it_composes_to() {
    let path = write_temp(
        "composed",
        "input cycle: u64\nextern limit_a: u64 = 5\nextern limit_b: u64 = 9\n\
         for k in [\"a\", \"b\"], n in {limit_{k}} {\n  z := add(n, 1)\n}\n",
    );
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    let all = format!("{stdout}{stderr}");
    assert!(ok, "{all}");
    assert!(all.contains("(2 activations)"), "{all}");
    assert!(all.contains("z=6") && all.contains("z=10"), "{all}");
    // A block's brace is still a block's: a body on the header's line.
    let path = write_temp("inline_body", "input cycle: u64\nfor k in 1..3 {z := k}\n");
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    assert!(ok && stdout.contains("z=2"), "{stdout}{stderr}");
}

/// A derived `for` adds its `where` to a base that already has one:
/// the two are one filter, as two `where`s in one statement are.
#[test]
fn a_derived_for_adds_its_where_to_a_filtered_base() {
    let path = write_temp(
        "derived_where",
        "input cycle: u64\nbase := for k in 1..9 where {k} > 2\n\
         for base where {k} < 6 order shuffle {\n  z := k\n}\n",
    );
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    let all = format!("{stdout}{stderr}");
    assert!(ok, "{all}");
    assert!(all.contains("(3 activations)"), "{all}");
}

/// An order's arguments are read or refused: a keyword the strategy
/// does not take, and a value that is not a number, are errors and
/// never dropped.
#[test]
fn an_order_refuses_an_argument_it_does_not_read() {
    for (order, expect) in [
        ("lex(bogus=3)", "takes no 'bogus' argument"),
        ("extrema(count=3)", "takes no 'count' argument"),
        ("shuffle(seed=abc)", "seed takes a whole number"),
    ] {
        let path = write_temp(
            "order_args",
            &format!("input cycle: u64\nfor a in 1..4, b in 1..4 order {order} {{\n  z := a\n}}\n"),
        );
        let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap()]);
        let all = format!("{stdout}{stderr}");
        assert!(!ok && all.contains(expect), "{order}: {all}");
    }
}

/// Sobol's axis limit is static, so a `for` over more axes is refused
/// when the program is checked, not when its traversal opens.
#[test]
fn sobol_over_too_many_axes_is_refused_at_check() {
    let clauses = |n: usize| {
        (1..=n)
            .map(|i| format!("a{i} in 1..3"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let program = |n: usize| {
        format!(
            "input cycle: u64\nfor {} order sobol/3 {{\n  z := a1\n}}\n",
            clauses(n)
        )
    };
    let path = write_temp("sobol_13", &program(13));
    let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap()]);
    assert!(ok, "{stdout}{stderr}");
    let path = write_temp("sobol_14", &program(14));
    let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap()]);
    let all = format!("{stdout}{stderr}");
    assert!(!ok && all.contains("sobol covers at most 13 axes"), "{all}");
}

/// Opening an `antidiagonal` order costs the count asked for, not the
/// size of an axis: the walk starts at the first value that can reach
/// the diagonal's sum.
#[test]
fn an_antidiagonal_order_opens_without_scanning_its_axes() {
    let path = write_temp(
        "antidiagonal",
        "input cycle: u64\nfor a in 0..4000000000, b in 0..4000000000 order antidiagonal/3 {\n  z := a + b\n}\n",
    );
    let started = std::time::Instant::now();
    let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
    let all = format!("{stdout}{stderr}");
    assert!(ok && all.contains("(3 activations)"), "{all}");
    assert!(all.contains("z=7999999998"), "{all}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "opened in {:?}",
        started.elapsed()
    );
}

/// A node that takes a `None` input itself answers the same on every
/// engine that carries one (none_semantics.md Rule 2): `default_or`
/// gives its fallback, `to_json` writes `null`, and a tile's hole
/// writes `null`. A compiled closure cannot see which slot is `None`,
/// so the step evaluates the node over typed values. Pure native
/// carries no `None` and refuses the read.
#[test]
fn a_node_that_takes_none_answers_alike_on_every_engine() {
    let path = write_temp(
        "none_accepting",
        "input cycle: u64\nextern n: u64\nextern label: str\n\
         s := default_or(n, 9)\nt := default_or(label, \"x\")\nj := to_json(n)\n\
         tile row : json := { \"c\": ${cycle}, \"n\": ${n}, \"l\": ${label} }\n",
    );
    let file = path.to_str().unwrap();
    for engine in ["interpreter", "closures", "native"] {
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            file,
            "--cycles",
            "1",
            "--engine",
            engine,
            "--emit",
            "jsonl",
            "--emit-outputs",
            "s,t,j",
        ]);
        assert!(ok, "{engine}: {stdout}{stderr}");
        assert_eq!(
            rows(&stdout),
            vec![r#"{"s":9,"t":"x","j":null}"#.to_string()],
            "{engine}: {stderr}"
        );
        let (ok, stdout, stderr) = run_binary(&[
            "run", file, "--cycles", "1", "--engine", engine, "--emit", "tile:row",
        ]);
        assert!(ok, "{engine}: {stdout}{stderr}");
        assert_eq!(
            rows(&stdout),
            vec![r#"{ "c": 0, "n": null, "l": null }"#.to_string()],
            "{engine}: {stderr}"
        );
        // With values, the closures run and the answers are the values'.
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            file,
            "n=3",
            "label=hi",
            "--cycles",
            "1",
            "--engine",
            engine,
            "--emit",
            "jsonl",
            "--emit-outputs",
            "s,t,j",
        ]);
        assert!(ok, "{engine}: {stdout}{stderr}");
        assert_eq!(
            rows(&stdout),
            vec![r#"{"s":3,"t":"hi","j":3}"#.to_string()],
            "{engine}: {stderr}"
        );
    }
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        file,
        "--cycles",
        "1",
        "--engine",
        "pure-native",
        "--emit",
        "jsonl",
    ]);
    assert!(!ok, "{stdout}{stderr}");
}

/// A run emits one row per cycle on every engine, whether or not a
/// value in the row changed since the cycle before: the emit binding
/// is `volatile`, so it runs at every pull and is never folded at
/// build. The programs here are the ones whose rows do not change: a
/// constant output, a constant beside a per-cycle output, a `const`
/// output, an output that reads only an extern with a default, and a
/// traversal body of a constant. Each is run in every format, for one,
/// two and three cycles, on each engine and in each provenance mode the
/// engine builds.
#[test]
fn every_engine_emits_one_row_per_cycle_whatever_changed() {
    // The program, and what each cycle's `map` row is, given the cycle.
    type RowOf = fn(u64) -> String;
    let programs: [(&str, &str, RowOf); 4] = [
        ("constant", "input cycle: u64\nz := 5\n", |_| {
            "z=5".to_string()
        }),
        (
            "constant_and_cycle",
            "input cycle: u64\nz := 5\nc := cycle + 1\n",
            |cycle| format!("z=5 c={}", cycle + 1),
        ),
        ("const_binding", "input cycle: u64\nconst z := 5\n", |_| {
            "z=5".to_string()
        }),
        (
            "extern_default",
            "input cycle: u64\nextern e: u64 = 7\nz := e + 1\n",
            |_| "z=8".to_string(),
        ),
    ];
    // Every engine, and each provenance mode it has a kernel for.
    let mut runs: Vec<Vec<&str>> = vec![
        vec!["--engine", "interpreter"],
        vec!["--engine", "interpreter", "--cones", "off"],
        vec!["--engine", "closures"],
    ];
    for mode in ["raw", "push", "pull", "push-pull"] {
        runs.push(vec!["--engine", "closures", "--provenance", mode]);
    }
    if cfg!(feature = "jit") {
        runs.push(vec!["--engine", "native"]);
        runs.push(vec!["--engine", "pure-native"]);
        for mode in ["raw", "pull", "push-pull"] {
            runs.push(vec!["--engine", "native", "--provenance", mode]);
        }
        for mode in ["raw", "push-pull"] {
            runs.push(vec!["--engine", "pure-native", "--provenance", mode]);
        }
    }
    let emitted = |file: &str, cycles: u64, format: &str, run: &[&str]| -> Vec<String> {
        let cycles = cycles.to_string();
        let mut args = vec!["run", file, "--cycles", &cycles, "--emit", format, "-q"];
        args.extend(run);
        let (ok, stdout, stderr) = run_binary(&args);
        assert!(ok, "{run:?} {format}: {stderr}");
        rows(&stdout)
    };
    for (name, program, row_of) in programs {
        let path = write_temp(name, program);
        let file = path.to_str().unwrap();
        for cycles in [1u64, 2, 3] {
            // The interpreter's rows are the reference, and the `map`
            // rows are checked against what the program says.
            let want_map: Vec<String> = (0..cycles).map(row_of).collect();
            assert_eq!(
                emitted(file, cycles, "map", &runs[0]),
                want_map,
                "{name} --cycles {cycles}"
            );
            for format in ["map", "csv", "jsonl"] {
                let want = emitted(file, cycles, format, &runs[0]);
                // csv has a header line before its rows.
                let header = usize::from(format == "csv");
                assert_eq!(
                    want.len(),
                    cycles as usize + header,
                    "{name} {format} --cycles {cycles}: {want:?}"
                );
                for run in &runs[1..] {
                    assert_eq!(
                        emitted(file, cycles, format, run),
                        want,
                        "{name} {format} --cycles {cycles} {run:?}"
                    );
                }
            }
        }
        // Without `--emit` a run prints no rows, on every engine.
        for run in &runs {
            let mut args = vec!["run", file, "--cycles", "2", "-q"];
            args.extend(run);
            let (ok, stdout, stderr) = run_binary(&args);
            assert!(ok, "{name} {run:?}: {stderr}");
            assert!(rows(&stdout).is_empty(), "{name} {run:?}: {stdout}");
        }
    }
    // A traversal body of a constant: one row per activation.
    let path = write_temp(
        "constant_body",
        "input cycle: u64\nfor i in [1, 2] {\n  z := 5\n}\n",
    );
    for engine in run_engines() {
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            path.to_str().unwrap(),
            "--cycles",
            "2",
            "--emit",
            "jsonl",
            "--emit-outputs",
            "z",
            "--engine",
            engine,
            "-q",
        ]);
        assert!(ok, "{engine}: {stderr}");
        assert_eq!(rows(&stdout), vec![r#"{"z":5}"#; 2], "{engine}: {stdout}");
    }
}

/// `explain … inputs` prints, for each extern, the type the kernel of
/// every engine reports for it by name and in `Kernel::externs`: the
/// command reads the type by index, and an input has one reported type
/// by name and by index. The command line compiles under the default
/// input variance, so its inputs are declared ones; the converted case
/// is `a_converted_input_reports_one_type_by_name_and_by_index` in
/// `input_variance.rs`.
#[test]
fn explain_inputs_prints_the_type_each_engine_reports() {
    use polydat::dsl::compile::{CompileOptions, compile};
    use polydat::{Engine, JitMode, Provenance};
    let program = "input cycle: u64\nextern n: dyn = 5\nextern m: u64 = 2\nextern s: str = \"a\"\ny := mod(n, 3) + m\nt := \"{s}-{cycle}\"\n";
    let path = write_temp("explain_inputs", program);
    for name in run_engines() {
        let engine = match name {
            "interpreter" => Engine::Interpreter(JitMode::Auto),
            "closures" => Engine::Closures(Provenance::Auto),
            "native" => Engine::Native(Provenance::Auto),
            _ => Engine::PureNative(Provenance::Auto),
        };
        let options = CompileOptions::default().engine(engine);
        let kernel = compile(program, &options).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (ok, stdout, stderr) = run_binary(&[
            "explain",
            path.to_str().unwrap(),
            "--engine",
            name,
            "inputs",
        ]);
        assert!(ok, "{name}: {stderr}");
        let externs = kernel.externs();
        assert_eq!(externs.len(), 3, "{name}: {externs:?}");
        for (input, ty) in externs {
            assert_eq!(kernel.input_port_type(&input), Some(ty), "{name}: {input}");
            let line = stdout
                .lines()
                .find(|l| l.split_whitespace().nth(1) == Some(input.as_str()))
                .unwrap_or_else(|| panic!("{name}: no line for `{input}`:\n{stdout}"));
            assert_eq!(
                line.split_whitespace().nth(2),
                Some(format!("{ty:?}").as_str()),
                "{name}: {line}"
            );
        }
    }
}

/// The engines a `--engine` flag names in this build.
fn run_engines() -> Vec<&'static str> {
    let mut engines = vec!["interpreter", "closures"];
    if cfg!(feature = "jit") {
        engines.extend(["native", "pure-native"]);
    }
    engines
}

/// The `u64` a jsonl row holds under `key`.
fn field(row: &str, key: &str) -> u64 {
    let json: serde_json::Value =
        serde_json::from_str(row).unwrap_or_else(|e| panic!("row `{row}` is not JSON: {e}"));
    json[key]
        .as_u64()
        .unwrap_or_else(|| panic!("row `{row}` has no integer `{key}`"))
}

/// Run a traversal program on `engine`, emitting `outputs` as jsonl:
/// the rows and what the run reported beside them.
fn traverse_on(file: &str, engine: &str, outputs: &str, args: &[&str]) -> (Vec<String>, String) {
    let mut all = vec!["run", file];
    all.extend(args);
    all.extend([
        "--engine",
        engine,
        "--emit",
        "jsonl",
        "--emit-outputs",
        outputs,
    ]);
    let (ok, stdout, stderr) = run_binary(&all);
    assert!(ok, "{engine} {args:?}: {stdout}{stderr}");
    (rows(&stdout), stderr)
}

/// A `for` over a cursor's `partitions` projection activates once per
/// partition on every engine, each element the partition a body cursor
/// is narrowed with, and the activations visit every ordinal of the
/// cursor once (for_traversal.md §3.3). The list is the clause's
/// against the extent, whether both are literals, resolved when the
/// cursor is compiled, or wires, resolved by the projection's node when
/// the traversal opens.
#[test]
fn a_for_over_a_cursors_partitions_activates_once_per_partition_on_every_engine() {
    let literal = write_temp(
        "partitions_literal",
        "input cycle: u64\ncursor rows = range(0, 10) over \"*/4\"\n\
         for p in rows.partitions {\n  cursor part = range(0, 10) over p\n  \
         row := part.ordinal\n  idx := part.cursor.idx\n}\n",
    );
    let computed = write_temp(
        "partitions_computed",
        "input cycle: u64\nextern total: u64 = 10\nextern spec: str = \"*/4\"\n\
         cursor rows = range(0, total) over spec\n\
         for p in rows.partitions {\n  cursor part = range(0, total) over p\n  \
         row := part.ordinal\n  idx := part.cursor.idx\n}\n",
    );
    for engine in run_engines() {
        for file in [&literal, &computed] {
            let (got, stderr) = traverse_on(file.to_str().unwrap(), engine, "row,idx", &[]);
            assert!(stderr.contains("(4 activations)"), "{engine}: {stderr}");
            // `*/4` of ten ordinals: [0, 3), [3, 5), [5, 8), [8, 10).
            let want: Vec<(u64, u64)> = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3]
                .into_iter()
                .enumerate()
                .map(|(row, idx)| (row as u64, idx))
                .collect();
            let pairs: Vec<(u64, u64)> = got
                .iter()
                .map(|r| (field(r, "row"), field(r, "idx")))
                .collect();
            assert_eq!(pairs, want, "{engine}: {file:?}");
        }
        // The extent and the spec are the host's to set: the list
        // follows them, and still covers the cursor once.
        let (got, stderr) = traverse_on(
            computed.to_str().unwrap(),
            engine,
            "row,idx",
            &["total=12", "spec=*/3"],
        );
        assert!(stderr.contains("(3 activations)"), "{engine}: {stderr}");
        let visited: Vec<u64> = got.iter().map(|r| field(r, "row")).collect();
        assert_eq!(visited, (0..12).collect::<Vec<u64>>(), "{engine}");
        let indices: Vec<u64> = got.iter().map(|r| field(r, "idx")).collect();
        assert_eq!(indices, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], "{engine}");
    }
}

/// A cursor with no `over` clause has one partition, the whole of its
/// extent, `[0, extent)`: a `for` over its `partitions` activates once
/// and walks every ordinal of the range, from its start, `range(5, 25)`
/// 5 to 24.
#[test]
fn a_cursor_with_no_over_clause_has_one_partition_on_every_engine() {
    let path = write_temp(
        "partitions_whole",
        "input cycle: u64\ncursor rows = range(5, 25)\n\
         for p in rows.partitions {\n  cursor part = range(5, 25) over p\n  \
         row := part.ordinal\n  s := start_of(p)\n  e := end_of(p)\n  \
         n := partition_count_of(p)\n}\n",
    );
    for engine in run_engines() {
        let (got, stderr) = traverse_on(
            path.to_str().unwrap(),
            engine,
            "row,s,e,n",
            &["--cycles", "20"],
        );
        assert!(stderr.contains("(1 activations)"), "{engine}: {stderr}");
        assert_eq!(got.len(), 20, "{engine}: {got:?}");
        for (i, row) in got.iter().enumerate() {
            assert_eq!(
                (
                    field(row, "row"),
                    field(row, "s"),
                    field(row, "e"),
                    field(row, "n")
                ),
                (5 + i as u64, 0, 20, 1),
                "{engine}"
            );
        }
    }
}

/// A body's cursor walks its range from its start, on every engine,
/// whether the bounds are literals, constants the build folds, or an
/// extern the host sets: `range(500, 504)` is 500 to 503, never 0 to 3.
/// A partition is positions in the extent, so the second half of
/// `range(500, 508) over "*/2"` is 504 to 507.
#[test]
fn a_body_cursor_walks_its_range_from_its_start_on_every_engine() {
    let literal = write_temp(
        "range_start_literal",
        "input cycle: u64\nfor k in 1..2 {\n  cursor b = range(500, 504)\n  y := b.ordinal\n}\n",
    );
    let folded = write_temp(
        "range_start_folded",
        "input cycle: u64\nconst lo := 500\nfor k in 1..2 {\n  cursor b = range(lo, lo + 4)\n  y := b.ordinal\n}\n",
    );
    let runtime = write_temp(
        "range_start_runtime",
        "input cycle: u64\nextern lo: u64 = 500\nfor k in 1..2 {\n  cursor b = range(lo, lo + 4)\n  y := b.ordinal\n}\n",
    );
    let partitioned = write_temp(
        "range_start_partitioned",
        "input cycle: u64\ncursor rows = range(500, 508) over \"*/2\"\n\
         for p in rows.partitions {\n  cursor b = range(500, 508) over p\n  y := b.ordinal\n}\n",
    );
    for engine in run_engines() {
        for file in [&literal, &folded, &runtime] {
            let (got, _) = traverse_on(file.to_str().unwrap(), engine, "y", &["--cycles", "10"]);
            let walked: Vec<u64> = got.iter().map(|r| field(r, "y")).collect();
            assert_eq!(walked, [500, 501, 502, 503], "{engine}: {file:?}");
        }
        let (got, _) = traverse_on(runtime.to_str().unwrap(), engine, "y", &["lo=7"]);
        let walked: Vec<u64> = got.iter().map(|r| field(r, "y")).collect();
        assert_eq!(walked, [7, 8, 9, 10], "{engine}");
        let (got, _) = traverse_on(partitioned.to_str().unwrap(), engine, "y", &[]);
        let walked: Vec<u64> = got.iter().map(|r| field(r, "y")).collect();
        assert_eq!(walked, (500..508).collect::<Vec<u64>>(), "{engine}");
    }
}

/// `partitions` is a wire of the scope that declares the cursor: a
/// binding reads it, on every engine, and it is the whole list whichever
/// partition the cursor is narrowed to.
#[test]
fn a_cursors_partitions_is_a_wire_a_binding_reads_on_every_engine() {
    let path = write_temp(
        "partitions_wire",
        "input cycle: u64\nextern total: u64 = 10\n\
         cursor rows = range(0, total) over \"*/4\"\n\
         n := partition_count(rows.partitions)\n\
         s := start_of(partition_at(rows.partitions, mod(cycle, 4)))\n\
         mine := rows.cursor.idx\n",
    );
    for engine in run_engines() {
        let (got, _) = traverse_on(
            path.to_str().unwrap(),
            engine,
            "n,s,mine",
            &["--partition", "2", "--cycles", "4"],
        );
        let triples: Vec<(u64, u64, u64)> = got
            .iter()
            .map(|r| (field(r, "n"), field(r, "s"), field(r, "mine")))
            .collect();
        assert_eq!(
            triples,
            [(4, 0, 2), (4, 3, 2), (4, 5, 2), (4, 8, 2)],
            "{engine}"
        );
    }
}

/// A projection the scope has no wire for is a compile error that says
/// what the name is, as a `for` source and in an expression, under
/// `pragma strict` or not: never a run with no activations, and never
/// an unknown-wire message naming the flattened wire
/// (for_traversal.md §3.3).
#[test]
fn a_projection_with_no_wire_is_refused_with_what_the_name_is() {
    for (name, program, message) in [
        (
            "for_not_a_cursor",
            "input cycle: u64\nextern rows: str = \"*/4\"\nfor p in rows.partitions {\n  z := p\n}\n",
            "error: `for p in rows.partitions` at line 3, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "for_unbound",
            "input cycle: u64\nfor p in rows.partitions {\n  z := p\n}\n",
            "error: `for p in rows.partitions` at line 2, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "for_unbound_strict",
            "pragma strict\ninput cycle: u64\nfor p in rows.partitions {\n  z := p\n}\n",
            "error: `for p in rows.partitions` at line 3, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "producer_not_a_cursor",
            "input cycle: u64\nsweep := for p in rows.partitions\n",
            "error: `sweep := for p in rows.partitions` at line 2, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "binding_not_a_cursor",
            "input cycle: u64\nz := rows.partitions\n",
            "error: `rows.partitions` at line 2, col 6: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "argument_not_a_cursor",
            "input cycle: u64\nn := partition_count(rows.partitions)\n",
            "error: `rows.partitions` at line 2, col 22: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`",
        ),
        (
            "for_extending",
            "input cycle: u64\ncursor rows = until_passes(10, 2)\nfor p in rows.partitions {\n  z := p\n}\n",
            "error: `for p in rows.partitions` at line 3, col 1: source `rows.partitions`: cursor `rows` is an extending cursor, whose extent grows as it runs, so it has no partition list; `partitions` is a projection of a cursor over `range(start, end)`",
        ),
        (
            "for_no_such_projection",
            "input cycle: u64\ncursor rows = range(0, 10) over \"*/2\"\nfor p in rows.parts {\n  z := p\n}\n",
            "error: `for p in rows.parts` at line 3, col 1: source `rows.parts`: cursor `rows` has no projection `parts`; its projections are `ordinal`, `partitions`, `cursor`, and `cursor` has the fields `idx`, `partition_count`, `start_pct`, `end_pct`, `start_ordinal` and `end_ordinal`",
        ),
        (
            "binding_cursor_without_over",
            "input cycle: u64\ncursor rows = range(0, 10)\nz := rows.cursor\n",
            "error: `rows.cursor` at line 3, col 6: cursor `rows` has no projection `cursor`; its projections are `ordinal`, `partitions`; a cursor declared `over` a partition also has `cursor`",
        ),
        (
            "for_inside_an_expression",
            "input cycle: u64\ncursor rows = range(0, 10) over \"*/2\"\nfor p in subdivide(rows.cursor, 2) {\n  z := p\n}\n",
            "error: `for p in subdivide(rows.cursor, 2)` at line 3, col 1: the projection `rows.cursor` of the cursor `rows` is read inside a source expression; a source reads a cursor's projection only as the whole source (`x in rows.cursor`), so bind it to a name first (`v := rows.cursor`) and read the name",
        ),
    ] {
        let path = write_temp(name, program);
        let (ok, stdout, stderr) = run_binary(&["run", path.to_str().unwrap(), "--cycles", "1"]);
        let all = format!("{stdout}{stderr}");
        assert!(!ok, "{name}: {all}");
        assert_eq!(stderr.trim_end(), message, "{name}");
        assert!(
            !all.contains("__") && !all.contains("activations"),
            "{name}: {all}"
        );
    }
}

/// `--emit tile:<name>` renders, on every engine, a tile whose
/// projection body reads a wire declared after the tile, a projection
/// over a partition list, and a projection over the `partitions` of a
/// cursor declared after the tile (polytile.md §5.3, §5.4).
#[test]
fn a_tile_projection_reads_its_scope_and_binds_partitions_on_every_engine() {
    for (name, program, args, want) in [
        (
            "tile_reads_later_wire",
            "input cycle: u64\ntile t := { @for k in 1..3 { ${mod(x, 10) + cycle} } }\nx := 43\n",
            &[][..],
            "{ 33 }",
        ),
        (
            "tile_over_partitions",
            "input cycle: u64\ntile t := \"@for p in partitions(\\\"*/3\\\", 30) {${start_of(p)}}\"\n",
            &[][..],
            "01020",
        ),
        (
            "tile_over_cursor_partitions",
            "input cycle: u64\n\
             tile t : json := [@for p in rows.partitions { [${start_of(p)}, ${end_of(p)}] }]\n\
             cursor rows = range(0, 10) over \"*/4\"\n",
            &["--partition", "1"][..],
            "[[0, 3],[3, 5],[5, 8],[8, 10]]",
        ),
    ] {
        let path = write_temp(name, program);
        for engine in run_engines() {
            let mut all = vec!["run", path.to_str().unwrap(), "--cycles", "1"];
            all.extend(["--engine", engine, "--emit", "tile:t"]);
            all.extend(args);
            let (ok, stdout, stderr) = run_binary(&all);
            assert!(ok, "{name} on {engine}: {stdout}{stderr}");
            assert_eq!(rows(&stdout), [want], "{name} on {engine}: {stderr}");
        }
    }
}

/// Emitted rows write an `f32` or `f16` output as the float it holds,
/// as the shortest text that reads back as it at its own width, in
/// every format and in a tile, on every engine in each provenance mode
/// it has, and so does a traversal's row when nothing is emitted
/// (type_system.md §2.3, §3.5). The values are the narrow floats
/// nearest 0.1, which the `f64` holding each writes with every digit
/// the widening keeps and which are written `0.1`; a sign, an infinity
/// and a `NaN`, which are written as an `f64`'s are; and an unset one,
/// written as an unset `f64` is.
#[test]
fn emitted_narrow_floats_are_their_numbers_on_every_engine() {
    let program = "input cycle: u64\n\
                   extern a: f32 = 0.1\n\
                   extern b: f32 = -2.5\n\
                   extern h: f16 = 0.1\n\
                   extern i: f32\n\
                   extern z: f16\n\
                   extern n: f32\n\
                   extern m: f64\n\
                   s :=\"{a}|{h}\"\n\
                   tile t : json := { \"a\": ${a}, \"b\": ${b: f32}, \"h\": ${h} }\n";
    let path = write_temp("narrow_floats", program);
    let file = path.to_str().unwrap();
    // What the narrow floats nearest 0.1 are written as.
    let (a, h) = (0.1f64, 0.1f64);
    let mut runs: Vec<Vec<&str>> = vec![
        vec!["--engine", "interpreter"],
        vec!["--engine", "interpreter", "--cones", "off"],
    ];
    for mode in ["raw", "push", "pull", "push-pull"] {
        runs.push(vec!["--engine", "closures", "--provenance", mode]);
    }
    if cfg!(feature = "jit") {
        for mode in ["raw", "pull", "push-pull"] {
            runs.push(vec!["--engine", "native", "--provenance", mode]);
        }
        for mode in ["raw", "push-pull"] {
            runs.push(vec!["--engine", "pure-native", "--provenance", mode]);
        }
    }
    for run in &runs {
        let emitted = |format: &str, outputs: &str| -> Vec<String> {
            let mut args = vec!["run", file, "--cycles", "1", "--emit", format, "-q"];
            if !outputs.is_empty() {
                args.extend(["--emit-outputs", outputs]);
            }
            args.extend(["i=-inf", "z=NaN"]);
            args.extend(run.iter().copied());
            let (ok, stdout, stderr) = run_binary(&args);
            assert!(ok, "{run:?} {format}: {stderr}");
            rows(&stdout)
        };
        let outputs = "a,b,h,i,z,s";
        assert_eq!(
            emitted("jsonl", outputs),
            [format!(
                r#"{{"a":{a:?},"b":-2.5,"h":{h:?},"i":null,"z":null,"s":"{a:?}|{h:?}"}}"#
            )],
            "{run:?}"
        );
        assert_eq!(
            emitted("map", outputs),
            [format!("a={a:?} b=-2.5 h={h:?} i=-inf z=NaN s={a:?}|{h:?}")],
            "{run:?}"
        );
        assert_eq!(
            emitted("csv", outputs),
            [
                "a,b,h,i,z,s".to_string(),
                format!("{a:?},-2.5,{h:?},-inf,NaN,{a:?}|{h:?}")
            ],
            "{run:?}"
        );
        assert_eq!(
            emitted("tile:t", ""),
            [format!(r#"{{ "a": {a:?}, "b": -2.5, "h": {h:?} }}"#)],
            "{run:?}"
        );
        // An unset narrow float is emitted as an unset `f64` is. Pure
        // native carries no `None`, and refuses the read of one.
        // Each is a row that writes its absence: `null` in `jsonl`, and
        // its pair left out in `map`.
        if !run.contains(&"pure-native") {
            assert_eq!(emitted("jsonl", "n"), [r#"{"n":null}"#], "{run:?}");
            assert_eq!(emitted("jsonl", "m"), [r#"{"m":null}"#], "{run:?}");
            assert_eq!(emitted("map", "s,n"), emitted("map", "s,m"), "{run:?}");
        }
    }

    // A traversal's rows, with nothing emitted, write each output by
    // its declared type.
    let path = write_temp(
        "narrow_floats_traversal",
        "input cycle: u64\nextern a: f32 = 0.1\nfor k in 1..2 {\n  y := a\n}\n",
    );
    for engine in run_engines() {
        let (ok, stdout, stderr) = run_binary(&[
            "run",
            path.to_str().unwrap(),
            "--cycles",
            "1",
            "-q",
            "--engine",
            engine,
        ]);
        assert!(ok, "{engine}: {stderr}");
        assert_eq!(rows(&stdout), [format!("0/0/0 y={a:?}")], "{engine}");
    }
}

/// A row whose value is `None` is written, never dropped, on every
/// engine that keeps a `None`: `jsonl` writes `null`, `csv` an empty
/// field (the empty string is `""`), and `map` leaves the pair out. The
/// run emits one row per cycle and succeeds. Pure native refuses the
/// read of an unset extern, and the run fails rather than emitting
/// nothing.
#[test]
fn a_row_with_a_none_value_is_written_on_every_engine() {
    let path = write_temp(
        "none_rows",
        "input cycle: u64\nextern e: u64\nextern s: str = \"\"\ny := e + 1\nz := cycle\nw := s\n",
    );
    for engine in run_engines() {
        let run = |format: &str| {
            let (ok, stdout, stderr) = run_binary(&[
                "run",
                path.to_str().unwrap(),
                "--cycles",
                "2",
                "-q",
                "--engine",
                engine,
                "--emit",
                format,
            ]);
            (ok, rows(&stdout), stderr)
        };
        if engine == "pure-native" {
            let (ok, rows, _) = run("jsonl");
            assert!(!ok && rows.is_empty(), "{engine}: {rows:?}");
            continue;
        }
        let (ok, jsonl, stderr) = run("jsonl");
        assert!(ok, "{engine}: {stderr}");
        assert_eq!(
            jsonl,
            [r#"{"y":null,"z":0,"w":""}"#, r#"{"y":null,"z":1,"w":""}"#],
            "{engine}"
        );
        let (ok, csv, stderr) = run("csv");
        assert!(ok, "{engine}: {stderr}");
        assert_eq!(csv, ["y,z,w", r#",0,"""#, r#",1,"""#], "{engine}");
        let (ok, map, stderr) = run("map");
        assert!(ok, "{engine}: {stderr}");
        assert_eq!(map, ["z=0 w=", "z=1 w="], "{engine}");
    }
}

/// `--emit` names every format it takes when it refuses one, `json`
/// among them, and takes `json` as `jsonl`.
#[test]
fn an_unknown_emit_format_names_json_among_the_formats() {
    let path = write_temp("emit_formats", "input cycle: u64\nz := cycle\n");
    let (ok, _, stderr) = run_binary(&["run", path.to_str().unwrap(), "--emit", "yaml"]);
    assert!(!ok);
    assert!(
        stderr.contains("use map, csv, jsonl (or json), or tile:<name>"),
        "{stderr}"
    );
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        path.to_str().unwrap(),
        "--cycles",
        "1",
        "-q",
        "--emit",
        "json",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(rows(&stdout), [r#"{"z":0}"#]);
}

/// A spec-parsing node in a `for` body whose spec is the tuple value is
/// refused at build with the node's own reason, and nothing panics on
/// the way: the placeholder values the body is typed with fail the
/// node's `validate`, which returns an error, so no setup panics with a
/// message the default hook prints to stderr.
#[test]
fn a_spec_refused_in_a_for_body_prints_no_panic() {
    for (node, why) in [
        (
            "weighted_pick",
            "bad constant weighted_pick: malformed entry 'a', expected 'value:weight'",
        ),
        (
            "weighted_u64",
            "bad constant weighted_u64: expected 'value:weight', got 'a'",
        ),
        (
            "weighted_strings",
            "bad constant weighted_strings: expected 'value:weight', got 'a'",
        ),
    ] {
        let path = write_temp(
            &format!("for_spec_{node}"),
            &format!(
                "input cycle: u64\nfor s in [\"1:1;2:1\", \"3:1\"] {{\n    p := {node}(cycle, s)\n}}\n"
            ),
        );
        let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap()]);
        assert!(!ok, "{node}: {stdout}");
        assert!(!stderr.contains("panicked"), "{node}: {stderr}");
        assert_eq!(
            stderr.trim_end(),
            format!(
                "error: `for s in [\"1:1;2:1\", \"3:1\"]` at line 2, col 1: body failed to \
                 compile: {why}"
            ),
            "{node}"
        );
    }
}

/// `--fibers` with several counts runs the program once per count and
/// reports one row per run, each its own `--cycles`, as text and as
/// JSON; one count reports as before; a sweep writes no rows, so it
/// refuses `--emit` by naming the counts.
#[test]
fn a_fiber_sweep_reports_one_run_per_count() {
    let path = write_temp("fiber_sweep", "input cycle: u64\nh := hash(cycle)\n");
    let file = path.to_str().unwrap();
    let (ok, stdout, stderr) = run_binary(&[
        "run", file, "--cycles", "64", "--fibers", "1,2,4", "--report", "json", "-q",
    ]);
    assert!(ok, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    let sweep = report["sweep"]
        .as_array()
        .unwrap_or_else(|| panic!("{report}"));
    let fibers: Vec<u64> = sweep
        .iter()
        .map(|r| r["fibers"].as_u64().unwrap())
        .collect();
    assert_eq!(fibers, [1, 2, 4], "{report}");
    for run in sweep {
        assert_eq!(run["cycles"], 64, "{report}");
        assert_eq!(
            run["fiber_busy_ns"].as_array().map(Vec::len),
            run["fibers"].as_u64().map(|n| n as usize),
            "{report}"
        );
        assert!(run["cycles_per_second"].is_number(), "{report}");
        assert!(run["speedup"].is_number(), "{report}");
    }
    assert_eq!(sweep[0]["speedup"], 1.0, "{report}");
    assert!(report["engine"].is_string(), "{report}");

    let (ok, stdout, stderr) =
        run_binary(&["run", file, "--cycles", "64", "--fibers", "1,2", "-q"]);
    assert!(ok, "{stderr}");
    let header = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("fibers"))
        .unwrap_or_else(|| panic!("{stdout}"));
    assert!(
        header.contains("M cycles/s") && header.contains("speedup"),
        "{header}"
    );
    let runs = stdout
        .lines()
        .filter(|l| l.trim_end().ends_with('x'))
        .count();
    assert_eq!(runs, 2, "{stdout}");

    // One count: the single run's report, with no sweep.
    let (ok, stdout, stderr) = run_binary(&[
        "run", file, "--cycles", "8", "--fibers", "2", "--timing", "--report", "json", "-q",
    ]);
    assert!(ok, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(report["fibers"], 2, "{report}");
    assert!(report.get("sweep").is_none(), "{report}");

    let (ok, _, stderr) = run_binary(&[
        "run", file, "--cycles", "2", "--fibers", "1,2", "--emit", "jsonl", "-q",
    ]);
    assert!(!ok);
    assert!(
        stderr.contains("--fibers 1,2 runs a sweep") && stderr.contains("--emit"),
        "{stderr}"
    );
}

/// `--pin` binds each fiber to a CPU of a physical core of its own on
/// Linux, and reports the CPUs by fiber (`pinned_cpus`, empty
/// elsewhere, where it places nothing). A pinned run emits the rows an
/// unpinned one does, on every engine, a traversal's run among them.
#[test]
fn pinned_fibers_take_a_physical_core_each_and_emit_the_same_rows() {
    let path = write_temp("pinned", "input cycle: u64\nh := hash(cycle)\n");
    let file = path.to_str().unwrap();
    let rows_of = |engine: &str, pin: bool| {
        let mut args = vec![
            "run", file, "--cycles", "64", "--fibers", "2", "--emit", "jsonl", "--engine", engine,
            "-q",
        ];
        if pin {
            args.push("--pin");
        }
        let (ok, stdout, stderr) = run_binary(&args);
        assert!(ok, "{engine}: {stderr}");
        rows(&stdout)
    };
    for engine in ["interpreter", "closures", "native", "pure-native"] {
        if !cfg!(feature = "jit") && engine.ends_with("native") {
            continue;
        }
        assert_eq!(rows_of(engine, true), rows_of(engine, false), "{engine}");
    }
    let traversal = write_temp(
        "pinned_for",
        "input cycle: u64\nfor k in [1, 2, 3, 4] {\n  h := hash(cycle + k)\n}\n",
    );
    let (ok, _, stderr) = run_binary(&[
        "run",
        traversal.to_str().unwrap(),
        "--cycles",
        "4",
        "--fibers",
        "2",
        "--pin",
        "-q",
    ]);
    assert!(ok, "{stderr}");

    let (ok, stdout, stderr) = run_binary(&[
        "run", file, "--cycles", "64", "--fibers", "1,2", "--pin", "--report", "json", "-q",
    ]);
    assert!(ok, "{stderr}");
    let report: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    let pinned: Vec<usize> = report["sweep"][1]["pinned_cpus"]
        .as_array()
        .unwrap_or_else(|| panic!("{report}"))
        .iter()
        .map(|c| c.as_u64().unwrap() as usize)
        .collect();
    if cfg!(target_os = "linux") {
        assert_eq!(pinned.len(), 2, "{report}");
        let core = |cpu: usize| {
            let read = |what: &str| {
                std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{what}"))
                    .ok()
            };
            (read("physical_package_id"), read("core_id"))
        };
        // Two fibers take two cores where the machine has two.
        let cores: std::collections::HashSet<_> = (0..4096)
            .take_while(|cpu| {
                std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{cpu}")).exists()
            })
            .map(core)
            .collect();
        if cores.len() > 1 {
            assert_ne!(core(pinned[0]), core(pinned[1]), "{report}");
        }
    } else {
        assert!(pinned.is_empty(), "{report}");
    }
    let (ok, stdout, stderr) =
        run_binary(&["run", file, "--cycles", "64", "--fibers", "1,2", "-q"]);
    assert!(ok, "{stderr}");
    assert!(!stdout.contains("pinned"), "{stdout}");
}

/// A directory under the test target's temporary directory, named for
/// the test that uses it; a rerun overwrites the files it writes.
/// The stream example `name` (`examples/<name>.polydat`) run by the
/// command its header states (`// $ polydat run …`), in the crate's
/// directory, emits each row its header states (`// > <cycle> <row>`),
/// at that cycle: the host's appends fed from the example's data files
/// (`--append`), its closes (`--close`) and the end of its streams
/// (`--end-streams`).
fn stream_example_runs_as_its_header_states(name: &str) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(root.join(format!("examples/{name}.polydat")))
        .expect("the example is readable");
    let command: Vec<&str> = source
        .lines()
        .find_map(|l| l.strip_prefix("// $ polydat "))
        .unwrap_or_else(|| panic!("{name} states no command"))
        .split_whitespace()
        .collect();
    let expected: Vec<(usize, &str)> = source
        .lines()
        .filter_map(|l| l.strip_prefix("// > "))
        .map(|l| {
            let (cycle, row) = l.split_once(' ').expect("`<cycle> <row>`");
            (cycle.parse().expect("a cycle"), row)
        })
        .collect();
    assert!(!expected.is_empty(), "{name} states no row");
    let out = Command::new(env!("CARGO_BIN_EXE_polydat"))
        .current_dir(root)
        .args(&command)
        .output()
        .expect("polydat binary runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows = rows(&stdout);
    for (cycle, row) in expected {
        assert_eq!(
            rows.get(cycle).map(String::as_str),
            Some(row),
            "{name}: cycle {cycle}"
        );
    }
}

#[test]
fn streams_basics_runs_from_the_command_line() {
    stream_example_runs_as_its_header_states("streams_basics");
}

#[test]
fn streams_carried_runs_from_the_command_line() {
    stream_example_runs_as_its_header_states("streams_carried");
}

#[test]
fn streams_sliding_runs_from_the_command_line() {
    stream_example_runs_as_its_header_states("streams_sliding");
}

#[test]
fn streams_segments_runs_from_the_command_line() {
    stream_example_runs_as_its_header_states("streams_segments");
}

#[test]
fn streams_windowed_rule_runs_from_the_command_line() {
    stream_example_runs_as_its_header_states("streams_windowed_rule");
}

/// What `--append`, `--close` and `--end-streams` refuse, each before
/// the first cycle: a name that is no stream, a product stream fed or an
/// input stream closed, a line of the wrong number of values or one
/// that is no value of its member's type, and a run of several fibers.
#[test]
fn a_stream_feed_refuses_what_it_cannot_write() {
    let dir = target_dir("stream-feed");
    let program = dir.join("program.polydat");
    std::fs::write(
        &program,
        "input cycle: u64\ntype S := {a: f64, b: u64}\nextern xs: stream(f64, keep: 4)\n\
         extern ss: stream(S, keep: 4)\nseg := fold(for x in xs, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n",
    )
    .unwrap();
    let data = |file: &str, text: &str| {
        let path = dir.join(file);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_string()
    };
    let good = data("good.txt", "1.0\n2.0\n");
    let short = data("short.txt", "1.0\n2.0 3\n");
    let wrong = data("wrong.txt", "1.0 x\n");
    let file = program.to_str().unwrap();
    let cases: Vec<(Vec<String>, String)> = vec![
        (
            vec!["--append".into(), format!("nope={good}")],
            "`nope` is no stream of the program; its streams are: xs, ss, seg".into(),
        ),
        (
            vec!["--append".into(), format!("seg={good}")],
            "`seg` is the product stream of a fold with `split:`".into(),
        ),
        (
            vec!["--append".into(), format!("ss={short}")],
            format!(
                "{short} line 1: `ss` takes 2 values per element (a: f64, b: u64), and the line has 1"
            ),
        ),
        (
            vec!["--append".into(), format!("ss={wrong}")],
            format!("{wrong} line 1: `x` is no u64"),
        ),
        (
            vec!["--close".into(), "xs=2".into()],
            "`xs` is an input stream, which has no segments".into(),
        ),
        (
            vec![
                "--append".into(),
                format!("xs={good}"),
                "--fibers".into(),
                "2".into(),
            ],
            "write the streams of one kernel".into(),
        ),
    ];
    for (extra, want) in cases {
        let mut args: Vec<&str> = vec!["run", file, "--cycles", "2", "-q"];
        args.extend(extra.iter().map(String::as_str));
        let (ok, _, stderr) = run_binary(&args);
        assert!(!ok && stderr.contains(&want), "{extra:?}: {stderr}");
    }
    // Fed, closed and ended: two elements per cycle, segments of two,
    // and the end at the first cycle with nothing left.
    let (ok, stdout, stderr) = run_binary(&[
        "run",
        file,
        "--cycles",
        "3",
        "--append",
        &format!("xs={good}"),
        "--append-per-cycle",
        "2",
        "--end-streams",
        "--emit",
        "jsonl",
        "--emit-outputs",
        "seg",
        "-q",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(
        rows(&stdout),
        vec![r#"{"seg":[]}"#, r#"{"seg":[3.0]}"#, r#"{"seg":[3.0]}"#],
        "{stdout}"
    );
}

fn target_dir(name: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("binary-run-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A program that calls the standard library's `welford_step`, whose
/// body calls the standard library's `welford`.
const WELFORD_PROGRAM: &str =
    "input cycle: u64\nw := welford_step(welford_init(), cycle as f64)\nn := w.n\n";

/// A program file named for a standard-library module runs, calling the
/// standard library's: the binary does not load the program as a module
/// of its own directory, so it hides nothing and warns of nothing.
#[test]
fn a_program_named_for_a_stdlib_module_runs_and_hides_nothing() {
    let dir = target_dir("program-named-welford");
    let path = dir.join("welford.polydat");
    std::fs::write(&path, WELFORD_PROGRAM).unwrap();
    let file = path.to_str().unwrap();
    let (ok, stdout, stderr) = run_binary(&[
        "run", file, "--cycles", "1", "--start", "3", "--emit", "jsonl",
    ]);
    assert!(ok, "{stderr}");
    assert_eq!(
        rows(&stdout),
        vec![r#"{"w.n":1,"w.mean":3.0,"w.m2":0.0,"n":1}"#]
    );
    assert!(!stderr.contains("hides"), "{stderr}");
}

/// A module file beside the program whose name is a standard-library
/// module's is warned of on stderr by `run` and `check`, once, naming
/// the file and the standard-library file, and `run -q` is silent
/// about it.
#[test]
fn a_module_beside_the_program_that_hides_a_stdlib_module_is_warned_of() {
    let dir = target_dir("module-hides-welford");
    let shadow = dir.join("welford.polydat");
    std::fs::write(
        &shadow,
        "welford(n: u64, mean: f64, m2: f64) -> (n: u64, mean: f64, m2: f64) := {\n    n := n + 100\n    mean := mean\n    m2 := m2\n}\n",
    )
    .unwrap();
    let path = dir.join("program.polydat");
    std::fs::write(&path, WELFORD_PROGRAM).unwrap();
    let file = path.to_str().unwrap();
    let warning = format!(
        "warning: module `welford` resolves to {}, which hides the standard library's `welford` (reducers.polydat)",
        shadow.display()
    );
    let (ok, stdout, stderr) = run_binary(&["run", file, "--cycles", "1", "--emit", "jsonl"]);
    assert!(ok, "{stderr}");
    assert!(stdout.contains(r#""n":201"#), "{stdout}");
    assert_eq!(stderr.matches(&warning).count(), 1, "{stderr}");
    let (ok, _, stderr) = run_binary(&["check", file]);
    assert!(ok, "{stderr}");
    assert_eq!(stderr.matches(&warning).count(), 1, "{stderr}");
    let (ok, _, stderr) = run_binary(&["run", file, "--cycles", "1", "-q"]);
    assert!(ok, "{stderr}");
    assert!(!stderr.contains("hides"), "{stderr}");
}

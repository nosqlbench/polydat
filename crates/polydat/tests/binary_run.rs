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
        "--outputs",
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
        "--outputs",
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
        "--outputs",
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
    assert_eq!(second["b"], 1);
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
            "--outputs",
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
        "--outputs",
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
        "--outputs",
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
        "--outputs",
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

/// `--strict` is `pragma strict` at the program's top scope: a name a
/// comprehension reads that nothing binds compiles with a warning without
/// it and is refused with it.
#[test]
fn the_strict_flag_refuses_an_unbound_name() {
    let path = write_temp(
        "strict",
        "input cycle: u64\nfor k in 1..4 where {k} > {zz} {\n    s := u64_add(k, 1)\n}\n",
    );
    let (ok, _, stderr) = run_binary(&["check", path.to_str().unwrap()]);
    assert!(ok, "{stderr}");
    let (ok, stdout, stderr) = run_binary(&["check", path.to_str().unwrap(), "--strict"]);
    assert!(!ok, "{stdout}");
    assert!(
        stderr.contains("V3:") && stderr.contains("`zz`"),
        "{stderr}"
    );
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
        "--format",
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
            "--format",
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
        "input x: u64\na := hash(x)\nc := add(a, 1)\ns := default_or(c, 9)\nb := hash(c + s)\n",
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
    // Each output is given the region of the run engine.
    let outputs: Vec<&str> = closures
        .lines()
        .skip_while(|l| !l.starts_with("The region that produces each output"))
        .skip(1)
        .take_while(|l| l.starts_with("  ") && !l.starts_with("  ["))
        .collect();
    assert_eq!(outputs.len(), 6, "{closures}");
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

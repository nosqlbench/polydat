// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `polydat perf`: the suite runs from the built-in definition and from
//! a TOML file, reports grouped results, writes and reads saved results,
//! and names what it cannot run. Timings are kept tiny; these check the
//! command, not the numbers.

use std::process::Command;

fn perf(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_polydat"))
        .arg("perf")
        .args(["--rounds", "1", "--warmup-ms", "1", "--measure-ms", "5"])
        .args(args)
        .output()
        .expect("polydat binary runs");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn temp(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("polydat-perf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn the_builtin_suite_reports_each_group_and_engine() {
    let (ok, out, err) = perf(&["--engine", "interpreter", "--engine", "closures"]);
    assert!(ok, "{err}");
    for want in [
        "ladder",
        "conversions",
        "interpreter",
        "closures",
        "ns/cycle",
    ] {
        assert!(out.contains(want), "no `{want}` in:\n{out}");
    }
    assert!(
        out.contains("ladder ok") || out.contains("ladder BROKEN"),
        "{out}"
    );
}

#[test]
fn a_printed_config_runs_as_a_suite_file() {
    let (ok, toml, err) = perf(&["--print-config", "--group", "conversions"]);
    assert!(ok, "{err}");
    assert!(
        toml.contains("[[group]]") && toml.contains("conversions"),
        "{toml}"
    );
    let path = temp("suite.toml");
    std::fs::write(&path, &toml).unwrap();
    let (ok, out, err) = perf(&["--config", path.to_str().unwrap(), "--engine", "closures"]);
    assert!(ok, "{err}");
    assert!(
        out.contains("conversions") && out.contains("closures"),
        "{out}"
    );
}

#[test]
fn a_program_file_is_read_relative_to_the_suite() {
    let program = temp("prog.polydat");
    std::fs::write(&program, "input cycle: u64\nout := hash(cycle)\n").unwrap();
    let suite = temp("relative.toml");
    std::fs::write(
        &suite,
        "[[group]]\nname = \"hashing\"\nprogram = \"prog.polydat\"\nengines = [\"closures\"]\n",
    )
    .unwrap();
    let (ok, out, err) = perf(&["--config", suite.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(
        out.contains("hashing") && out.contains("prog.polydat"),
        "{out}"
    );
}

/// A group whose program declares an `extern` (here under a `const`
/// that a node's state constant reads) runs on every engine: a cycle
/// puts the coordinates alone, never the extern.
#[test]
fn a_program_with_an_extern_runs_as_a_group() {
    let suite = temp("extern.toml");
    std::fs::write(
        &suite,
        "[[group]]\nname = \"late\"\nsource = \"\"\"\ninput cycle: u64\nextern v: u64 = 1000\n\
         const k := v\no := shuffle(cycle, size: k)\n\"\"\"\noutputs = [\"o\"]\n\
         engines = [\"interpreter\", \"closures\"]\n",
    )
    .unwrap();
    let (ok, out, err) = perf(&["--config", suite.to_str().unwrap()]);
    assert!(ok, "{err}");
    assert!(
        out.contains("late") && out.contains("interpreter") && out.contains("closures"),
        "{out}"
    );
}

#[test]
fn a_round_is_reported_as_json() {
    let (ok, out, err) = perf(&["--round-json", "--group", "ladder", "--engine", "closures"]);
    assert!(ok, "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("one JSON report");
    let rungs = v["results"].as_array().unwrap();
    assert_eq!(rungs.len(), 1);
    assert_eq!(rungs[0]["engine"], "closures");
    assert_eq!(rungs[0]["rounds"].as_array().unwrap().len(), 1);
    // Instructions per cycle, one per round, where this system has an
    // instruction counter; none where it has not.
    match rungs[0].get("instructions").and_then(|i| i.as_array()) {
        Some(counts) => {
            assert_eq!(counts.len(), 1, "{v}");
            assert!(counts[0].as_f64().is_some_and(|c| c > 0.0), "{v}");
        }
        None => assert!(rungs[0].get("instructions").is_none(), "{v}"),
    }
}

/// The report has an instructions-per-cycle column, and a paired run
/// reports each binary's count beside its time: a binary paired with
/// itself does the same work, so where the counts are there they agree.
#[test]
fn instructions_per_cycle_are_reported_beside_time() {
    let args = ["--group", "ladder", "--engine", "native"];
    let (ok, out, err) = perf(&args);
    assert!(ok, "{err}");
    assert!(out.contains("instr/cycle"), "{out}");
    let me = env!("CARGO_BIN_EXE_polydat");
    let (ok, out, err) = perf(&[&args[..], &["--against", me]].concat());
    assert!(ok, "{err}");
    let header = out
        .lines()
        .find(|l| l.contains("this i/c"))
        .unwrap_or_else(|| panic!("{out}"));
    assert!(
        header.contains("other i/c") && header.contains("i/c delta"),
        "{header}"
    );
    let row = out
        .lines()
        .find(|l| l.trim_start().starts_with("native"))
        .unwrap_or_else(|| panic!("{out}"));
    let cells: Vec<&str> = row.split_whitespace().collect();
    let (this, other) = (cells[cells.len() - 3], cells[cells.len() - 2]);
    if this != "-" && other != "-" {
        let (this, other): (f64, f64) = (this.parse().unwrap(), other.parse().unwrap());
        assert!(
            (this - other).abs() <= other * 0.01,
            "one binary, two counts: {row}"
        );
    }
}

#[test]
fn saved_results_compare_against_a_new_run() {
    let saved = temp("saved.json");
    let args = ["--group", "ladder", "--engine", "closures"];
    let (ok, _, err) = perf(&[&args[..], &["--save", saved.to_str().unwrap()]].concat());
    assert!(ok, "{err}");
    let (ok, out, err) = perf(&[&args[..], &["--compare", saved.to_str().unwrap()]].concat());
    assert!(ok, "{err}");
    assert!(out.contains("saved") && out.contains("delta"), "{out}");
}

#[test]
fn an_unknown_engine_is_an_error_that_names_it() {
    let suite = temp("bad.toml");
    std::fs::write(
        &suite,
        "[[group]]\nname = \"g\"\nsource = \"input cycle: u64\\nout := hash(cycle)\"\nengines = [\"turbo\"]\n",
    )
    .unwrap();
    let (ok, _, err) = perf(&["--config", suite.to_str().unwrap()]);
    assert!(!ok);
    assert!(err.contains("turbo"), "{err}");
}

/// The checked-in cone spectrum suite runs: every generated group
/// builds, and the report says each graph's shape and size.
#[test]
fn the_cone_spectrum_suite_runs() {
    let suite = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/perf/cone_spectrum.toml"
    );
    let (ok, out, err) = perf(&["--config", suite, "--engine", "closures"]);
    assert!(ok, "{err}");
    for want in [
        "chains-64-one",
        "trunk-16-all",
        "lattice-16x8-one",
        "chain-256",
    ] {
        assert!(out.contains(want), "no `{want}` in:\n{out}");
    }
    assert!(out.contains("bindings, pulling 1 output(s)"), "{out}");
}

/// A group names its program exactly once.
#[test]
fn a_group_with_two_programs_is_an_error() {
    let suite = temp("two.toml");
    std::fs::write(
        &suite,
        "[[group]]\nname = \"g\"\nsource = \"input cycle: u64\\nout := hash(cycle)\"\ngenerate = { shape = \"chains\" }\n",
    )
    .unwrap();
    let (ok, _, err) = perf(&["--config", suite.to_str().unwrap()]);
    assert!(!ok);
    assert!(err.contains("more than once"), "{err}");
}

/// `perf` takes its engine flags as `run` does: each value a clap enum,
/// `auto` among them, an unknown one refused naming every value it
/// takes, and `interpreter` the interpreter with the cones `--cones`
/// says, reported in the header.
#[test]
fn perf_takes_the_engine_flags_run_takes() {
    let (ok, out, err) = perf(&[
        "--group",
        "conversions",
        "--engine",
        "interpreter",
        "--engine",
        "auto",
        "--cones",
        "off",
        "--provenance",
        "push-pull",
    ]);
    assert!(ok, "{err}");
    assert!(
        out.contains("provenance push-pull; interpreter cones off"),
        "{out}"
    );
    // The built-in groups name no `auto` rung, so the filter keeps the
    // interpreter's alone.
    assert!(
        out.contains("interpreter") && !out.contains("closures"),
        "{out}"
    );
    for (flag, value, names) in [
        ("--engine", "interpreter-cones", "pure-native"),
        ("--provenance", "eager", "push-pull"),
        ("--cones", "some", "force"),
    ] {
        let (ok, _, err) = perf(&[flag, value]);
        assert!(!ok, "{flag} {value}");
        assert!(err.contains(value) && err.contains(names), "{err}");
    }
    // A suite's names are checked when it loads, with the same values.
    let suite = temp("cones.toml");
    std::fs::write(
        &suite,
        "[settings]\ncones = \"sometimes\"\n[[group]]\nname = \"g\"\nsource = \"input cycle: u64\\nout := hash(cycle)\"\nengines = [\"interpreter\"]\n",
    )
    .unwrap();
    let (ok, _, err) = perf(&["--config", suite.to_str().unwrap()]);
    assert!(!ok);
    assert!(
        err.contains("unknown cones `sometimes`") && err.contains("force"),
        "{err}"
    );
}

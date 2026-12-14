// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Modules defined in the program itself resolve by name in that
//! compile, ahead of the filesystem and the library: `compile`
//! on a string sees them, and an author's definition shadows a library
//! node of the same name.

use polydat::dsl::CompileOptions;
use polydat::dsl::compile_interpreter;
use polydat::kernel::Kernel as _;

#[test]
fn a_module_defined_in_the_same_source_resolves_without_a_source_directory() {
    let src = "input cycle: u64\n\
        pair_sum(a: u64, b: u64) -> (total: u64) := {\n\
            total := a + b\n\
        }\n\
        s := pair_sum(cycle, 10)\n\
        t := pair_sum(s, s)\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[5]);
    assert_eq!(k.pull_ref("s").as_u64(), 15);
    assert_eq!(k.pull_ref("t").as_u64(), 30);
}

#[test]
fn a_local_module_shadows_a_library_node_of_the_same_name() {
    // `pick` is a library node; the program's own `pick` wins.
    let src = "input cycle: u64\n\
        pick(n: u64) -> (chosen: u64) := {\n\
            chosen := n * 2\n\
        }\n\
        r := pick(cycle)\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[21]);
    assert_eq!(k.pull_ref("r").as_u64(), 42);
    // Without the definition the library node is still the one called.
    let e = compile_interpreter(
        "input cycle: u64\nr := pick(cycle)\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("pick") || e.to_string().contains("inputs"),
        "{e}"
    );
}

#[test]
fn a_local_module_with_a_tile_resolves_too() {
    let src = "input cycle: u64\n\
        card(n: u64) -> (doc: str) := {\n\
            tile doc : json := {\"n\": ${n}, \"twice\": ${n * 2}}\n\
        }\n\
        d := card(cycle + 1)\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[4]);
    assert_eq!(k.pull_ref("d").as_str(), "{\"n\": 5, \"twice\": 10}");
}

#[test]
fn variadic_value_nodes_receive_typed_values() {
    // `json_array` sees numbers as numbers, not as their text.
    let src = "input cycle: u64\nf := to_f64(cycle) / 2.0\n\
        arr := json_array(cycle, f, \"s\")\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[7]);
    let arr: serde_json::Value =
        serde_json::from_str(&k.pull_ref("arr").to_display_string()).unwrap();
    assert_eq!(arr, serde_json::json!([7, 3.5, "s"]));
}

#[test]
fn as_casts_through_the_adapter_catalog() {
    // Every lossless catalog adapter is reachable through `as`, not only
    // the u64 -> f64 widening.
    let src = "input cycle: u64\nb := u64_gt(cycle, 1)\n\
        j := cycle as json\n\
        s := cycle as str\n\
        t := b as bool\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[3]);
    assert_eq!(k.pull_ref("j").to_display_string(), "3");
    assert_eq!(k.pull_ref("s").as_str(), "3");
    assert!(k.pull_ref("t").as_bool());
    // Narrowing is still refused with the explicit alternatives.
    let e = compile_interpreter(
        "input cycle: u64\nf := to_f64(cycle)\nn := f as u64\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("floor_u64"), "{e}");
}

#[test]
fn a_producer_bound_inside_a_module_projects_in_its_tiles() {
    let src = "input cycle: u64\n\
        grid(n: u64) -> (cells: str) := {\n\
            axes := for r in 0..2, c in 0..2\n\
            tile cells : text := \"@for axes sep \\\",\\\" {${r * n + c}} | @for axes where {c} > 0 sep \\\",\\\" {${r}}\"\n\
        }\n\
        g := grid(cycle + 10)\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[0]);
    assert_eq!(k.pull_ref("g").as_str(), "0,1,10,11 | 0,1");
    // Two calls bind two producers under their own prefixes.
    let src = format!("{src}h := grid(cycle + 100)\n");
    let mut k = compile_interpreter(&src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[0]);
    assert_eq!(k.pull_ref("h").as_str(), "0,1,100,101 | 0,1");
}

#[test]
fn module_string_parameters_spell_str_like_inputs_and_externs() {
    // `str` is the type keyword inputs and externs use; modules accept it,
    // and a string literal argument satisfies it.
    let src = "input cycle: u64\n\
        greet(name: str, n: u64) -> (line: str) := {\n\
            line := \"hello {name} #{n}\"\n\
        }\n\
        a := greet(\"world\", cycle)\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[3]);
    assert_eq!(k.pull_ref("a").as_str(), "hello world #3");
    // The library's older spelling `String` names the same type.
    let src = "input cycle: u64\n\
        greet(name: str) -> (line: str) := {\n\
            line := \"hi {name}\"\n\
        }\n\
        a := greet(\"there\")\n";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[0]);
    assert_eq!(k.pull_ref("a").as_str(), "hi there");
    // A literal of the wrong kind is still refused, in the keyword the
    // author will recognise.
    let e = compile_interpreter(
        "input cycle: u64\nf(name: str) -> (line: str) := {\n line := name\n}\na := f(7)\n",
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains(
            "its parameter `name` is str, and an integer literal is not a value of type str"
        ),
        "{e}"
    );
}

#[test]
fn library_directory_files_are_parsed_once_and_reread_when_modified() {
    use polydat::dsl::compile::{CompileOptions, compile_interpreter};
    let dir = std::env::temp_dir().join(format!("polydat-module-cache-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A file whose name is not the module's, so resolution scans the directory.
    let path = dir.join("helpers.polydat");
    std::fs::write(
        &path,
        "twice(n: u64) -> (out: u64) := {\n    out := n * 2\n}\n",
    )
    .unwrap();
    let program = "input cycle: u64\nr := twice(cycle)\n";
    let options = CompileOptions::default()
        .lib_paths(vec![dir.clone()])
        .context("cache test");
    let compile = || compile_interpreter(program, &options);
    let mut k = compile().unwrap();
    k.put_coordinates(&[4]);
    assert_eq!(k.pull_ref("r").as_u64(), 8);
    // A second compiler in the same process reuses the parse and agrees.
    let mut k = compile().unwrap();
    k.put_coordinates(&[5]);
    assert_eq!(k.pull_ref("r").as_u64(), 10);
    // An edit with a later modification time is seen on the next compile.
    std::fs::write(
        &path,
        "twice(n: u64) -> (out: u64) := {\n    out := n * 3\n}\n",
    )
    .unwrap();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(later)
        .unwrap();
    let mut k = compile().unwrap();
    k.put_coordinates(&[4]);
    assert_eq!(k.pull_ref("r").as_u64(), 12);
}

/// A refusal raised in the body of a module of a library file names the
/// file for a position of the body, and the program's own position for
/// an argument the program wrote, which the inlining substituted into
/// the body: each position carries its file. A position of the caller's
/// argument read as a line of the library's file, because the file was
/// added to whatever position the refusal began with. The same on every
/// engine and provenance mode.
#[test]
fn a_library_body_refusal_names_each_position_in_its_own_file() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("library_positions");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("bounded.polydat"),
        "// the bound comes from the caller\ninput v: u64\ninput hi: u64\n\
         bounded := hash_range(v, hi)\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("listed.polydat"),
        "// the bound is the body's own\ninput v: u64\n\
         listed := hash_range(v, [1, 2])\n",
    )
    .unwrap();
    let cases = [
        (
            "input cycle: u64\nb := bounded(v: cycle,\n    hi: cycle + 1)\n",
            "in `bounded` called at line 2, col 6: line 3, col 9: hash_range: max takes a \
             value fixed for the kernel's life; `(cycle + 1)` reads the input `cycle`, which \
             changes every cycle",
        ),
        (
            "input cycle: u64\nb := listed(v: cycle)\n",
            "in `listed` called at line 2, col 6: listed.polydat line 3, col 25: hash_range: \
             max expects u64, got a list",
        ),
    ];
    refused_on_every_engine(&dir, &cases);
}

/// A position in text the compiler reads a second time, a tile's hole
/// or a `for` source's generator, is the position of the tile or the
/// source that holds it, in that construct's file. Through 0.15.0's
/// first cut such a position was a line of the re-read text with no
/// file (`line 1, col 15`, or `line 2, col 30` of the probe that types
/// a generator), so a refusal in a library file's tile or `for` named
/// neither the file nor the line. The same on every engine and
/// provenance mode.
#[test]
fn a_library_tile_hole_or_for_source_refusal_names_the_file() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("library_reread_positions");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("holed.polydat"),
        "// a tile whose hole is refused\n\
         holed(v: u64) -> (o: str) := {\n  tile o := \"n=${hash_range(v, [1, 2])}\"\n}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("projected.polydat"),
        "// a tile whose projection's source is refused\n\
         projected(v: u64) -> (o: str) := {\n\
         \x20 tile o := \"@for k in hash_range(v, [1, 2]) { ${k} }\"\n}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("folded.polydat"),
        "// a fold whose `for` source is refused\n\
         folded(v: u64) -> (o: u64) := {\n\
         \x20 o := fold(for k in hash_range(v, [1, 2]), folded_step, 0)\n}\n\
         folded_step(acc: u64, x: u64) -> (o: u64) := { o := acc + x }\n",
    )
    .unwrap();
    let cases = [
        (
            "input cycle: u64\nb := holed(v: cycle)\n",
            "in `holed` called at line 2, col 6: a nested tile: hole `hash_range(cycle, [1, 2])`: \
             holed.polydat line 3, col 3: hash_range: max expects u64, got a list",
        ),
        (
            "input cycle: u64\nb := projected(v: cycle)\n",
            "in `projected` called at line 2, col 6: a nested tile: projection \
             `for k in hash_range(cycle, [1, 2])`: generator `hash_range(cycle, [1, 2])`: \
             projected.polydat line 3, col 3: hash_range: max expects u64, got a list",
        ),
        (
            "input cycle: u64\nb := folded(v: cycle)\n",
            "in `folded` called at line 2, col 6: folded.polydat line 3, col 8: `fold`: its \
             source `for k in hash_range(cycle, [1, 2])`: element 'k': cannot type generator \
             `hash_range(cycle, [1, 2])`: folded.polydat line 3, col 13: hash_range: max \
             expects u64, got a list",
        ),
    ];
    refused_on_every_engine(&dir, &cases);
}

/// Compile each `(program, refusal)` of `cases` against the library
/// directory `dir` on every engine and provenance mode, and check that
/// each is refused with an error that begins with its refusal.
fn refused_on_every_engine(dir: &std::path::Path, cases: &[(&str, &str)]) {
    use polydat::dsl::compile::compile;
    use polydat::{Engine, JitMode, Provenance};
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    for p in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        engines.push(Engine::Closures(p));
        if cfg!(feature = "jit") && p != Provenance::Push {
            engines.push(Engine::Native(p));
        }
        if cfg!(feature = "jit") && matches!(p, Provenance::Raw | Provenance::PushPull) {
            engines.push(Engine::PureNative(p));
        }
    }
    for (program, want) in cases {
        for engine in &engines {
            let options = CompileOptions::default()
                .lib_paths(vec![dir.to_path_buf()])
                .engine(*engine);
            match compile(program, &options) {
                Ok(_) => panic!("{engine}: built\n{program}"),
                Err(e) => assert!(e.to_string().starts_with(want), "{engine}: {e}"),
            }
        }
    }
}

/// A fresh directory under the test target's temporary directory, named
/// for the test that uses it; a rerun overwrites the files it writes.
fn module_dir(name: &str) -> std::path::PathBuf {
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("local-modules-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The program that calls the standard library's `welford_step`, whose
/// body calls the standard library's `welford`.
const WELFORD_PROGRAM: &str =
    "input cycle: u64\nw := welford_step(welford_init(), cycle as f64)\nn := w.n\nm := w.mean\n";

/// A `welford` module that adds 100 to the count it is given, so a
/// call that reaches it shows in the count.
const WELFORD_SHADOW: &str = "welford(n: u64, mean: f64, m2: f64) -> (n: u64, mean: f64, m2: f64) := {\n    n := n + 100\n    mean := mean\n    m2 := m2\n}\n";

/// A program read from a file is not a module of its own directory: a
/// program `welford.polydat` that calls the standard library's
/// `welford_step` gets the standard library's `welford`, not itself, and
/// hides nothing. Before, the file was found as the module `welford`
/// and the compile was refused for a binding the program has none of.
#[test]
fn a_program_file_is_not_a_module_of_its_own_directory() {
    let dir = module_dir("program-file");
    let path = dir.join("welford.polydat");
    std::fs::write(&path, WELFORD_PROGRAM).unwrap();
    let ledger = polydat::kernel::CompileLedger::new();
    let options = CompileOptions::default()
        .source_file(&path)
        .ledger(ledger.clone());
    let mut k = compile_interpreter(WELFORD_PROGRAM, &options).unwrap();
    k.put_coordinates(&[6]);
    assert_eq!(k.pull_ref("n").as_u64(), 1);
    assert_eq!(k.pull_ref("m").as_f64(), 6.0);
    assert_eq!(ledger.module_shadows(), []);
}

/// A module of the source directory or a library directory whose name
/// is a standard-library module's hides it, as the resolution order says
/// (module_system.md §2), and the compile ledger records it, naming the
/// file and the standard-library file: `welford.polydat` beside the
/// program is the `welford` the standard library's `welford_step` calls.
/// A directory with no such file records nothing.
#[test]
fn a_directory_module_that_hides_a_stdlib_module_is_on_the_ledger() {
    let dir = module_dir("stdlib-shadow");
    let shadow = dir.join("welford.polydat");
    std::fs::write(&shadow, WELFORD_SHADOW).unwrap();
    let program = dir.join("program.polydat");
    std::fs::write(&program, WELFORD_PROGRAM).unwrap();
    for options in [
        CompileOptions::default().source_file(&program),
        CompileOptions::default().lib_paths([dir.clone()]),
    ] {
        let ledger = polydat::kernel::CompileLedger::new();
        let options = options.ledger(ledger.clone());
        let mut k = compile_interpreter(WELFORD_PROGRAM, &options).unwrap();
        k.put_coordinates(&[6]);
        // `welford_init` and `welford_step` each build through the
        // directory's `welford`, which adds 100 to the count.
        assert_eq!(k.pull_ref("n").as_u64(), 201);
        let shadows = ledger.module_shadows();
        assert_eq!(
            shadows,
            [polydat::kernel::ModuleShadow {
                module: "welford".into(),
                file: shadow.clone(),
                stdlib_file: "reducers.polydat".into(),
            }]
        );
        let text = shadows[0].to_string();
        assert!(
            text.contains(&shadow.display().to_string()) && text.contains("reducers.polydat"),
            "{text}"
        );
    }
    let clean = module_dir("stdlib-no-shadow");
    let path = clean.join("program.polydat");
    std::fs::write(&path, WELFORD_PROGRAM).unwrap();
    let ledger = polydat::kernel::CompileLedger::new();
    let options = CompileOptions::default()
        .source_file(&path)
        .ledger(ledger.clone());
    let mut k = compile_interpreter(WELFORD_PROGRAM, &options).unwrap();
    k.put_coordinates(&[6]);
    assert_eq!(k.pull_ref("n").as_u64(), 1);
    assert_eq!(ledger.module_shadows(), []);
}

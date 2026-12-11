// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The dataset accessors against a real facet on disk.
//!
//! `tests/fixtures/vectordata` holds a catalog with one dataset,
//! `polydat-tiny`, in the on-disk format the `vectordata` crate reads:
//! six base vectors and three query vectors of dimension 3 (`fvec`),
//! a `u8` metadata facet with one value per base vector, an `i64`
//! predicates facet with one value per query, the ground truth of
//! each query (its two nearest base vectors and their squared
//! Euclidean distances, and its nearest base vector among those whose
//! metadata value is the query's predicate, and its two nearest with
//! those of another metadata value removed and the row padded with the
//! `-1` sentinel), and the variable-length
//! `ivvec` metadata results naming, per query, every base vector whose
//! metadata value is its predicate. The tests point the vectordata
//! client configuration at a per-process copy of that catalog and open
//! the dataset by name, so every read goes through the production
//! path: catalog resolution, `dataset.yaml`, and the typed, uniform,
//! and variable-length readers over the files. The two scalar facets
//! take both paths of the scalar reader, which reads at `i64`: the
//! `u8` metadata widens on each read, and the `i64` predicates borrow
//! in place. The answers are the
//! constants below, and every engine that builds the program gives
//! them.
//!
//! The binary facets are the output of [`facet_files`];
//! `the_fixture_is_what_its_generator_writes` holds the checked-in
//! bytes to it, and the ignored `write_the_fixture` writes them.
//! `the_ground_truth_is_the_true_nearest_neighbors` holds the
//! ground-truth constants to a brute-force search over the vectors.
//!
//! The same facets are also published over HTTP, by a loopback server
//! each test process starts, as a second catalog naming a copy of the
//! dataset per test that reads one ([`REMOTE_COPIES`]). They are read
//! the way a real remote dataset is: fetched in chunks into the
//! vectordata cache, then read from there.

#![cfg(feature = "vectordata")]

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Barrier, Mutex, OnceLock};

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile_interpreter, compile_to_assembler};
use polydat::dsl::registry::DefaultResolver;
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The dataset and profile the fixture catalog names.
const SOURCE: &str = "polydat-tiny:default";
/// The copies of the fixture's dataset the fixture server publishes,
/// as `(name, directory)`: one per test that reads one, so what a test
/// fetches into the cache is never what another expects to fetch. Each
/// takes another name than the local dataset's, because a name two
/// catalogs give is ambiguous.
const REMOTE_COPIES: [(&str, &str); 4] = [
    ("polydat-tiny-remote", "tiny"),
    ("polydat-tiny-remote-open", "open"),
    ("polydat-tiny-remote-solo", "solo"),
    ("polydat-tiny-remote-herd", "herd"),
];
/// The remote copy a test prebuffers.
const REMOTE_SOURCE: &str = "polydat-tiny-remote:default";
/// The remote copy a test reads with no prebuffer.
const REMOTE_OPEN_SOURCE: &str = "polydat-tiny-remote-open:default";
/// The remote copy one thread opens cold, for the requests one open
/// makes.
const REMOTE_SOLO_SOURCE: &str = "polydat-tiny-remote-solo:default";
/// The remote copy many threads open cold at once.
const REMOTE_HERD_SOURCE: &str = "polydat-tiny-remote-herd:default";
/// The metadata value of each base vector.
const METADATA: [u8; 6] = [2, 0, 2, 5, 2, 0];
/// The predicate value of each query.
const PREDICATES: [i32; 3] = [2, 5, 2];
/// The dimension of every vector.
const DIM: usize = 3;
/// The two nearest base vectors of each query, nearest first.
const NEIGHBORS: [[i32; 2]; 3] = [[0, 1], [1, 0], [1, 2]];
/// The squared Euclidean distance from each query to each of its
/// [`NEIGHBORS`].
const DISTANCES: [[f32; 2]; 3] = [[0.5625, 1.0625], [0.5625, 2.0625], [2.0625, 4.5625]];
/// The nearest base vector of each query among those whose metadata
/// value is the query's predicate.
const FILTERED_NEIGHBORS: [[i32; 1]; 3] = [[0], [3], [2]];
/// The squared Euclidean distance from each query to its
/// [`FILTERED_NEIGHBORS`].
const FILTERED_DISTANCES: [[f32; 1]; 3] = [[0.5625], [15.5625], [4.5625]];
/// Each query's [`NEIGHBORS`] with those whose metadata value is not
/// the query's predicate removed, in rank order, and padded to depth
/// with the `-1` sentinel: one survivor, none, and one.
const POSTFILTERED_NEIGHBORS: [[i32; 2]; 3] = [[0, -1], [-1, -1], [2, -1]];
/// The squared Euclidean distance from each query to each of its
/// [`POSTFILTERED_NEIGHBORS`], with infinity beside a sentinel, as the
/// vectordata writer pads a distance row.
const POSTFILTERED_DISTANCES: [[f32; 2]; 3] = [
    [0.5625, f32::INFINITY],
    [f32::INFINITY, f32::INFINITY],
    [4.5625, f32::INFINITY],
];
/// The base vectors whose metadata value is each query's predicate.
const METADATA_RESULTS: [&[i32]; 3] = [&[0, 2, 4], &[3], &[0, 2, 4]];

/// Base vector `i`: `[i, i + 0.5, -i]`, exact in `f32`.
fn base_vector(i: usize) -> Vec<f32> {
    let x = i as f32;
    vec![x, x + 0.5, -x]
}

/// Query vector `q`: `[q + 0.25, 1, -0.5]`, exact in `f32`.
fn query_vector(q: usize) -> Vec<f32> {
    vec![q as f32 + 0.25, 1.0, -0.5]
}

/// Records in the `xvec` layout: each one a little-endian `i32`
/// dimension followed by that many 4-byte little-endian values. The
/// `fvec`, `ivec`, and `ivvec` files all have it; an `fvec` or `ivec`
/// has one dimension throughout, and an `ivvec` a dimension per record.
fn xvec<T: Copy, R: AsRef<[T]>>(
    records: impl IntoIterator<Item = R>,
    le: fn(T) -> [u8; 4],
) -> Vec<u8> {
    let mut out = Vec::new();
    for r in records {
        let r = r.as_ref();
        out.extend_from_slice(&(r.len() as i32).to_le_bytes());
        for x in r {
            out.extend_from_slice(&le(*x));
        }
    }
    out
}

/// The six base vectors as an `fvec` file: the base facet of the
/// fixture.
fn base_file() -> Vec<u8> {
    xvec((0..METADATA.len()).map(base_vector), f32::to_le_bytes)
}

/// The fixture's binary facets, by file name under `tiny/`. A scalar
/// facet is its values back to back, little-endian, with the element
/// type named by the extension.
fn facet_files() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (BASE_FILE, base_file()),
        (
            "query_vectors.fvec",
            xvec((0..PREDICATES.len()).map(query_vector), f32::to_le_bytes),
        ),
        ("metadata_content.u8", METADATA.to_vec()),
        (
            "metadata_predicates.i64",
            PREDICATES
                .iter()
                .flat_map(|p| i64::from(*p).to_le_bytes())
                .collect(),
        ),
        ("neighbor_indices.ivec", xvec(NEIGHBORS, i32::to_le_bytes)),
        ("neighbor_distances.fvec", xvec(DISTANCES, f32::to_le_bytes)),
        (
            "prefiltered_neighbor_indices.ivec",
            xvec(FILTERED_NEIGHBORS, i32::to_le_bytes),
        ),
        (
            "prefiltered_neighbor_distances.fvec",
            xvec(FILTERED_DISTANCES, f32::to_le_bytes),
        ),
        (
            "postfiltered_neighbor_indices.ivec",
            xvec(POSTFILTERED_NEIGHBORS, i32::to_le_bytes),
        ),
        (
            "postfiltered_neighbor_distances.fvec",
            xvec(POSTFILTERED_DISTANCES, f32::to_le_bytes),
        ),
        (
            "metadata_results.ivvec",
            xvec(METADATA_RESULTS, i32::to_le_bytes),
        ),
    ]
}

/// The squared Euclidean distance between two vectors.
fn squared_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// The base vectors a query's ground truth ranks, `(distance, ordinal)`
/// nearest first, among the ordinals `admit` accepts.
fn ranked(q: usize, admit: impl Fn(usize) -> bool) -> Vec<(f32, i32)> {
    let query = query_vector(q);
    let mut all: Vec<(f32, i32)> = (0..METADATA.len())
        .filter(|&i| admit(i))
        .map(|i| (squared_l2(&base_vector(i), &query), i as i32))
        .collect();
    all.sort_by(|a, b| a.partial_cmp(b).expect("distances are finite"));
    all
}

/// The ground-truth constants are what a brute-force search over the
/// fixture's vectors finds, with no ties to break.
#[test]
fn the_ground_truth_is_the_true_nearest_neighbors() {
    for q in 0..PREDICATES.len() {
        let all = ranked(q, |_| true);
        assert!(all[1].0 < all[2].0, "query {q}: a tie at the second place");
        let top: Vec<(f32, i32)> = DISTANCES[q].iter().copied().zip(NEIGHBORS[q]).collect();
        assert_eq!(all[..2], top[..], "query {q}");

        let matching = |i: usize| i32::from(METADATA[i]) == PREDICATES[q];
        let filtered = ranked(q, matching);
        assert!(
            filtered.len() < 2 || filtered[0].0 < filtered[1].0,
            "query {q}: a tie at the first filtered place"
        );
        assert_eq!(
            filtered[0],
            (FILTERED_DISTANCES[q][0], FILTERED_NEIGHBORS[q][0]),
            "query {q}"
        );

        let results: Vec<i32> = (0..METADATA.len())
            .filter(|&i| matching(i))
            .map(|i| i as i32)
            .collect();
        assert_eq!(results, METADATA_RESULTS[q], "query {q}");

        let mut survivors: Vec<(f32, i32)> = top
            .iter()
            .copied()
            .filter(|(_, i)| matching(*i as usize))
            .collect();
        survivors.resize(top.len(), (f32::INFINITY, -1));
        let post: Vec<(f32, i32)> = POSTFILTERED_DISTANCES[q]
            .iter()
            .copied()
            .zip(POSTFILTERED_NEIGHBORS[q])
            .collect();
        assert_eq!(survivors, post, "query {q}: postfiltered");
    }
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vectordata")
}

/// The base file of the fixture, by name.
const BASE_FILE: &str = "base_vectors.fvec";

/// Copy the directory tree at `from` to `to`.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap_or_else(|e| panic!("create {}: {e}", to.display()));
    for entry in std::fs::read_dir(from).unwrap_or_else(|e| panic!("read {}: {e}", from.display()))
    {
        let entry = entry.expect("a directory entry");
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target)
                .unwrap_or_else(|e| panic!("copy {}: {e}", entry.path().display()));
        }
    }
}

/// Point the vectordata client at a copy of the fixture catalog, and
/// at the fixture server publishing another copy, once per process.
///
/// The client reads its catalog list from `catalogs.yaml` under
/// `$VECTORDATA_HOME`, which is the crate's seam for isolating its
/// configuration; the file goes in a directory of this process's own
/// under the target's scratch space, naming by absolute path a copy of
/// the fixture catalog in the same directory. The copy is there
/// because the variable-length reader writes an offset index
/// (`IDXFOR__<file>.i32`) beside the file it opens, and a test process
/// writes that only into its own copy. The suite runs one process per
/// test under nextest, so the variable is set before any thread of
/// this process reads it.
///
/// The server publishes a copy of the fixture's `tiny/` directory per
/// entry of [`REMOTE_COPIES`], beside a listing naming each. With
/// `$VECTORDATA_HOME` set, the
/// client caches what it fetches under `$VECTORDATA_HOME/cache`, which
/// starts empty here so the first fetch of a remote facet goes over
/// HTTP.
fn use_fixture_catalog() {
    static HOME: OnceLock<PathBuf> = OnceLock::new();
    HOME.get_or_init(|| {
        let home = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("vectordata-home-{}", std::process::id()));
        for dir in ["catalog", "remote", "cache"] {
            let dir = home.join(dir);
            if dir.exists() {
                std::fs::remove_dir_all(&dir)
                    .unwrap_or_else(|e| panic!("clear {}: {e}", dir.display()));
            }
        }
        let copy = home.join("catalog");
        copy_tree(&fixture_dir(), &copy);
        let catalog = copy.to_string_lossy().replace('\\', "/");

        let remote = home.join("remote");
        let listing = std::fs::read_to_string(fixture_dir().join("catalog.json"))
            .expect("read the fixture catalog");
        let entry = listing
            .trim()
            .strip_prefix('[')
            .and_then(|l| l.strip_suffix(']'))
            .expect("the fixture catalog is a list of one entry");
        let (local_name, local_path) = ("\"name\": \"polydat-tiny\"", "\"path\": \"tiny/");
        assert!(
            entry.contains(local_name) && entry.contains(local_path),
            "the fixture catalog's entry is polydat-tiny at tiny/"
        );
        let entries: Vec<String> = REMOTE_COPIES
            .iter()
            .map(|(name, dir)| {
                copy_tree(&fixture_dir().join("tiny"), &remote.join(dir));
                entry
                    .replace(local_name, &format!("\"name\": \"{name}\""))
                    .replace(local_path, &format!("\"path\": \"{dir}/"))
            })
            .collect();
        std::fs::write(
            remote.join("catalog.json"),
            format!("[{}]\n", entries.join(",")),
        )
        .expect("write the remote catalog");
        let server = serve(remote);

        std::fs::write(
            home.join("catalogs.yaml"),
            format!("fixture: '{catalog}'\nremote: 'http://{server}/'\n"),
        )
        .expect("write catalogs.yaml");
        // SAFETY: set once, before the first catalog read of this
        // process; nothing else in the process writes the variable.
        unsafe { std::env::set_var("VECTORDATA_HOME", &home) };
        home
    });
}

/// The facet files the fixture server has been asked for, as
/// `(directory, file name)`, one entry per request of any method, in
/// the order they arrived.
static FACET_REQUESTS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// The facet files of the copy under `dir` the fixture server has been
/// asked for so far, by name.
fn facet_requests(dir: &str) -> Vec<String> {
    FACET_REQUESTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|(d, _)| d == dir)
        .map(|(_, name)| name.clone())
        .collect()
}

/// Serve the files under `root` over HTTP on a loopback port for the
/// rest of the process, and return its address. Each request for one
/// of the fixture's facet files is recorded in [`FACET_REQUESTS`].
fn serve(root: PathBuf) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind the fixture server");
    let addr = listener.local_addr().expect("the fixture server's address");
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let root = root.clone();
            std::thread::spawn(move || answer(stream, &root));
        }
    });
    addr
}

/// Answer one HTTP/1.1 request on `stream` from the files under
/// `root`, then close the connection: `GET` and `HEAD`, with a single
/// `Range: bytes=start-[end]` answered as `206 Partial Content`, the
/// way a static file server publishes a dataset.
fn answer(stream: TcpStream, root: &Path) {
    let mut reader = BufReader::new(&stream);
    let mut request = String::new();
    if reader.read_line(&mut request).is_err() {
        return;
    }
    let mut range = None;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.trim().eq_ignore_ascii_case("range")
        {
            range = value.trim().strip_prefix("bytes=").map(str::to_string);
        }
    }
    let mut parts = request.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return;
    };
    let path = target
        .split('?')
        .next()
        .unwrap_or("")
        .trim_start_matches('/');
    if let Some((dir, name)) = path.split_once('/')
        && facet_files().iter().any(|(facet, _)| *facet == name)
    {
        FACET_REQUESTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((dir.to_string(), name.to_string()));
    }
    let body = if path.split('/').any(|segment| segment == "..") {
        None
    } else {
        std::fs::read(root.join(path)).ok()
    };
    let mut out = &stream;
    let Some(body) = body else {
        let _ = out
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let total = body.len();
    let span = range.and_then(|r| {
        let (start, end) = r.split_once('-')?;
        let start: usize = start.parse().ok()?;
        let end = match end {
            "" => total.checked_sub(1)?,
            end => end.parse::<usize>().ok()?.min(total.checked_sub(1)?),
        };
        (start <= end).then_some((start, end))
    });
    let (status, bytes, content_range) = match span {
        Some((start, end)) => (
            "206 Partial Content",
            &body[start..=end],
            format!("Content-Range: bytes {start}-{end}/{total}\r\n"),
        ),
        None => ("200 OK", &body[..], String::new()),
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\n{content_range}\
         Content-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = out.write_all(head.as_bytes());
    if method != "HEAD" {
        let _ = out.write_all(bytes);
    }
}

/// Every engine a program can be built on in this build.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Force),
    ];
    for m in [Provenance::Raw, Provenance::PushPull, Provenance::Auto] {
        all.push(Engine::Closures(m));
        all.push(Engine::Native(m));
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// Handles a host opens, by name: each `(name, call)` pair is a
/// binding pulled from an interpreter kernel, and the handle it holds
/// is the one the host passes to another kernel as an extern.
fn opened(bindings: &[(&str, String)]) -> Vec<(String, Value)> {
    use_fixture_catalog();
    let src: String = bindings
        .iter()
        .map(|(name, call)| format!("{name} := {call}\n"))
        .collect();
    let mut k = compile_interpreter(&src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    bindings
        .iter()
        .map(|(name, _)| {
            let h = k.pull_ref(name).clone();
            assert!(matches!(h, Value::Handle(_)), "{name} is a handle: {h:?}");
            (name.to_string(), h)
        })
        .collect()
}

/// Build `src` on every engine, set `externs`, and check each output
/// against `expected(output, cycle)` for cycles `0..cycles`, as display
/// text. Every engine builds the program, each dataset node running
/// its kit on the compiled engines, so a refusal fails the check.
fn check_on_every_engine(
    src: &str,
    externs: &[(String, Value)],
    outputs: &[&str],
    cycles: u64,
    expected: impl Fn(&str, u64) -> String,
) {
    use_fixture_catalog();
    for engine in engines() {
        let mut k = kernel_on(engine, src, externs);
        for c in 0..cycles {
            k.put_coordinates(&[c]);
            for out in outputs {
                assert_eq!(
                    k.pull(out).to_display_string(),
                    expected(out, c),
                    "{engine}: {out} at cycle {c}\n{src}"
                );
            }
        }
    }
}

/// `src` built on `engine`, with `externs` set.
fn kernel_on(engine: Engine, src: &str, externs: &[(String, Value)]) -> Box<dyn Kernel> {
    let asm = compile_to_assembler(src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut k = asm
        .compile(engine)
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
    for (name, value) in externs {
        k.set_input(name, value.clone())
            .unwrap_or_else(|e| panic!("{engine}: set {name}: {e}\n{src}"));
    }
    k
}

fn metadata_at(i: u64) -> String {
    METADATA[i as usize % METADATA.len()].to_string()
}

fn predicate_at(q: u64) -> String {
    PREDICATES[q as usize % PREDICATES.len()].to_string()
}

fn metadata_count(v: u64) -> String {
    METADATA
        .iter()
        .filter(|m| **m as u64 == v)
        .count()
        .to_string()
}

fn predicate_count(v: u64) -> String {
    PREDICATES
        .iter()
        .filter(|p| **p as u64 == v)
        .count()
        .to_string()
}

/// The ordinals of `facet` whose value is `v`, ascending, as display
/// text.
fn ordinals_of<T: Copy + Into<i64>>(facet: &[T], v: u64) -> String {
    let ords: Vec<i32> = (0..facet.len())
        .filter(|&i| facet[i].into() == v as i64)
        .map(|i| i as i32)
        .collect();
    Value::VecI32(SliceArc::from_vec(ords)).to_display_string()
}

/// The metadata and predicate answers, by output name. The length of
/// each ordinals list is the matching count.
fn facet_answer(out: &str, c: u64) -> String {
    match out {
        "meta" => metadata_at(c),
        "pred" => predicate_at(c),
        "meta_n" => METADATA.len().to_string(),
        "meta_of" | "meta_ords_n" => metadata_count(c),
        "pred_of" | "pred_ords_n" => predicate_count(c),
        "meta_ords" => ordinals_of(&METADATA, c),
        "pred_ords" => ordinals_of(&PREDICATES, c),
        other => panic!("no answer for {other}"),
    }
}

const FACET_OUTPUTS: [&str; 9] = [
    "meta",
    "pred",
    "meta_n",
    "meta_of",
    "pred_of",
    "meta_ords",
    "pred_ords",
    "meta_ords_n",
    "pred_ords_n",
];

/// The list lengths the facet tests read beside the lists.
const ORDINAL_LENGTHS: &str = "meta_ords_n := vec_len_i32(meta_ords)\n\
                               pred_ords_n := vec_len_i32(pred_ords)\n";

/// The fixture's ordinals lists, spelled out: base ordinals by
/// metadata value and query ordinals by predicate value, so the
/// generated answers above are checked against a known table.
#[test]
fn the_ordinals_answers_are_the_known_lists() {
    let known: [(&str, u64, &[i32]); 7] = [
        ("meta_ords", 0, &[1, 5]),
        ("meta_ords", 2, &[0, 2, 4]),
        ("meta_ords", 5, &[3]),
        ("meta_ords", 7, &[]),
        ("pred_ords", 2, &[0, 2]),
        ("pred_ords", 5, &[1]),
        ("pred_ords", 0, &[]),
    ];
    for (out, v, list) in known {
        let expected = Value::VecI32(SliceArc::from_vec(list.to_vec())).to_display_string();
        assert_eq!(facet_answer(out, v), expected, "{out} of {v}");
    }
}

/// A source string into a `Handle` port of a function with a default
/// resolver compiles to the resolver call (type_system.md §1.8): the
/// compiled graph holds a `dataset_open` node between the string and
/// the accessor, reading the string and the facet the accessor names.
#[test]
fn a_source_string_compiles_to_the_resolver_call() {
    use polydat::kernel::WireSource;
    let src = "input cycle: u64\n\
               extern source: str\n\
               meta := metadata_value_at(source, cycle)\n";
    let kernel = compile_interpreter(src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    let program = kernel.program();
    let find = |name: &str| {
        (0..program.node_count())
            .find(|&i| program.node_meta(i).name == name)
            .unwrap_or_else(|| panic!("the compiled graph has no {name} node"))
    };
    let accessor = find("metadata_value_at");
    let WireSource::NodeOutput(resolver, 0) = program.node_wiring(accessor)[0] else {
        panic!(
            "the accessor's handle is not a node output: {:?}",
            program.node_wiring(accessor)
        );
    };
    assert_eq!(program.node_meta(resolver).name, "dataset_open");
    let wiring = program.node_wiring(resolver);
    assert!(
        matches!(wiring[0], WireSource::Input(i) if program.input_name_by_idx(i) == Some("source")),
        "the resolver reads the source string: {wiring:?}"
    );
    let WireSource::NodeOutput(facet, 0) = wiring[1] else {
        panic!("the facet is not a node output: {wiring:?}");
    };
    let mut out = vec![polydat::ast::Value::None];
    program.node_ref(facet).eval(&[], &mut out);
    assert_eq!(out[0].to_display_string(), "metadata_content");
}

/// The accessors called with the dataset's source string, which
/// promotes to the facet each one names. The value index wraps modulo
/// the record count, and the counted values run past every value the
/// facets hold, so a value no record carries counts zero.
#[test]
fn facet_accessors_read_the_fixture_through_a_source_string() {
    let src = format!(
        "input cycle: u64\n\
         meta := metadata_value_at(\"{SOURCE}\", cycle)\n\
         pred := predicate_value_at(\"{SOURCE}\", cycle)\n\
         meta_n := metadata_content_count(\"{SOURCE}\")\n\
         meta_of := metadata_count_of(\"{SOURCE}\", to_i64(cycle))\n\
         pred_of := predicate_count_of(\"{SOURCE}\", to_i64(cycle))\n\
         meta_ords := metadata_ordinals_of(\"{SOURCE}\", to_i64(cycle))\n\
         pred_ords := predicate_ordinals_of(\"{SOURCE}\", to_i64(cycle))\n\
         {ORDINAL_LENGTHS}"
    );
    check_on_every_engine(&src, &[], &FACET_OUTPUTS, 8, facet_answer);
}

/// The same answers through handles `dataset_open` resolves in the
/// program.
#[test]
fn facet_accessors_read_the_fixture_through_opened_handles() {
    let src = format!(
        "input cycle: u64\n\
         content := dataset_open(\"{SOURCE}\", \"metadata_content\")\n\
         preds := dataset_open(\"{SOURCE}\", \"metadata_predicates\")\n\
         meta := metadata_value_at(content, cycle)\n\
         pred := predicate_value_at(preds, cycle)\n\
         meta_n := metadata_content_count(content)\n\
         meta_of := metadata_count_of(content, to_i64(cycle))\n\
         pred_of := predicate_count_of(preds, to_i64(cycle))\n\
         meta_ords := metadata_ordinals_of(content, to_i64(cycle))\n\
         pred_ords := predicate_ordinals_of(preds, to_i64(cycle))\n\
         {ORDINAL_LENGTHS}"
    );
    check_on_every_engine(&src, &[], &FACET_OUTPUTS, 8, facet_answer);
}

/// The same answers with the facet handles opened by the host and
/// passed in as externs, so the program calls no resolver.
#[test]
fn facet_accessors_read_the_fixture_through_handle_externs() {
    let externs = opened(&[
        (
            "content",
            format!("dataset_open(\"{SOURCE}\", \"metadata_content\")"),
        ),
        (
            "preds",
            format!("dataset_open(\"{SOURCE}\", \"metadata_predicates\")"),
        ),
    ]);
    let src = format!(
        "input cycle: u64\n\
         extern content: handle\n\
         extern preds: handle\n\
         meta := metadata_value_at(content, cycle)\n\
         pred := predicate_value_at(preds, cycle)\n\
         meta_n := metadata_content_count(content)\n\
         meta_of := metadata_count_of(content, to_i64(cycle))\n\
         pred_of := predicate_count_of(preds, to_i64(cycle))\n\
         meta_ords := metadata_ordinals_of(content, to_i64(cycle))\n\
         pred_ords := predicate_ordinals_of(preds, to_i64(cycle))\n\
         {ORDINAL_LENGTHS}"
    );
    check_on_every_engine(&src, &externs, &FACET_OUTPUTS, 8, facet_answer);
}

/// The global ordinal of local row `l` among the base records carrying
/// a metadata value is the list's element at `l`
/// (docs/design/runtime_model.md §9.1): with value 2 the matching
/// records are base ordinals 0, 2 and 4, so rows 0, 1, 2 map to them,
/// and the rank of each back through `vec_position_i32` is its row.
#[test]
fn metadata_ordinals_of_maps_a_local_row_to_its_global_ordinal() {
    let src = format!(
        "input cycle: u64\n\
         matching := metadata_ordinals_of(\"{SOURCE}\", to_i64(2))\n\
         rows := metadata_count_of(\"{SOURCE}\", to_i64(2))\n\
         l := cycle % rows\n\
         global := vec_at_i32(matching, l)\n\
         row := vec_position_i32(matching, global)\n"
    );
    let globals = [0, 2, 4];
    for g in globals {
        assert_eq!(METADATA[g], 2, "base ordinal {g} carries the value 2");
    }
    check_on_every_engine(
        &src,
        &[],
        &["rows", "global", "row"],
        6,
        |out, c| match out {
            "rows" => "3".to_string(),
            "global" => globals[c as usize % 3].to_string(),
            "row" => (c % 3).to_string(),
            other => panic!("no answer for {other}"),
        },
    );
}

/// The facets the fixture's profile declares: every facet a dataset
/// node reads.
const FIXTURE_FACETS: [&str; 13] = [
    "base",
    "query",
    "neighbor_indices",
    "neighbor_distances",
    "filtered_neighbor_indices",
    "filtered_neighbor_distances",
    "prefiltered_neighbor_indices",
    "prefiltered_neighbor_distances",
    "postfiltered_neighbor_indices",
    "postfiltered_neighbor_distances",
    "metadata_results",
    "metadata_content",
    "metadata_predicates",
];

/// Every facet accessor: its name, the facet it resolves, and the
/// arguments after the handle.
const ACCESSORS: [(&str, &str, &str); 40] = [
    ("vector_at", "base", ", cycle"),
    ("vector_count", "base", ""),
    ("vector_dim", "base", ""),
    ("query_vector_at", "query", ", cycle"),
    ("query_count", "query", ""),
    ("neighbor_indices_at", "neighbor_indices", ", cycle"),
    ("neighbor_count", "neighbor_indices", ""),
    ("neighbor_distances_at", "neighbor_distances", ", cycle"),
    (
        "filtered_neighbor_indices_at",
        "filtered_neighbor_indices",
        ", cycle",
    ),
    (
        "filtered_neighbor_distances_at",
        "filtered_neighbor_distances",
        ", cycle",
    ),
    (
        "prefiltered_neighbor_indices_at",
        "prefiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "prefiltered_neighbor_distances_at",
        "prefiltered_neighbor_distances",
        ", cycle",
    ),
    (
        "postfiltered_neighbor_indices_at",
        "postfiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "postfiltered_neighbor_distances_at",
        "postfiltered_neighbor_distances",
        ", cycle",
    ),
    ("neighbor_live_indices_at", "neighbor_indices", ", cycle"),
    ("neighbor_live_depth_at", "neighbor_indices", ", cycle"),
    ("neighbor_full_rows", "neighbor_indices", ", 1"),
    ("neighbor_empty_rows", "neighbor_indices", ", 1"),
    ("neighbor_recall_ceiling", "neighbor_indices", ", 1"),
    (
        "prefiltered_neighbor_live_indices_at",
        "prefiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "prefiltered_neighbor_live_depth_at",
        "prefiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "prefiltered_neighbor_full_rows",
        "prefiltered_neighbor_indices",
        ", 1",
    ),
    (
        "prefiltered_neighbor_empty_rows",
        "prefiltered_neighbor_indices",
        ", 1",
    ),
    (
        "prefiltered_neighbor_recall_ceiling",
        "prefiltered_neighbor_indices",
        ", 1",
    ),
    (
        "postfiltered_neighbor_live_indices_at",
        "postfiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "postfiltered_neighbor_live_depth_at",
        "postfiltered_neighbor_indices",
        ", cycle",
    ),
    (
        "postfiltered_neighbor_full_rows",
        "postfiltered_neighbor_indices",
        ", 1",
    ),
    (
        "postfiltered_neighbor_empty_rows",
        "postfiltered_neighbor_indices",
        ", 1",
    ),
    (
        "postfiltered_neighbor_recall_ceiling",
        "postfiltered_neighbor_indices",
        ", 1",
    ),
    ("metadata_results_at", "metadata_results", ", cycle"),
    ("metadata_results_len_at", "metadata_results", ", cycle"),
    ("metadata_results_count", "metadata_results", ""),
    ("admitted_rows_at", "metadata_results", ", cycle"),
    ("metadata_value_at", "metadata_content", ", cycle"),
    ("metadata_content_count", "metadata_content", ""),
    ("metadata_count_of", "metadata_content", ", to_i64(cycle)"),
    (
        "metadata_ordinals_of",
        "metadata_content",
        ", to_i64(cycle)",
    ),
    ("predicate_value_at", "metadata_predicates", ", cycle"),
    (
        "predicate_count_of",
        "metadata_predicates",
        ", to_i64(cycle)",
    ),
    (
        "predicate_ordinals_of",
        "metadata_predicates",
        ", to_i64(cycle)",
    ),
];

/// The accessors that read `metadata_content` or `metadata_predicates`
/// as records, with the arguments after the handle. This fixture
/// publishes both facets as one scalar per base vector or query, which
/// they refuse, so they are checked against vectordata's record
/// fixture instead (`polydat-core/tests/dataset_values.rs` and
/// `record_fields.rs`).
const RECORD_ACCESSORS: [(&str, &str); 17] = [
    ("record_field_str", ", \"anything\""),
    ("record_field_bool", ", \"anything\""),
    ("record_field_i64", ", \"anything\""),
    ("record_field_f64", ", \"anything\""),
    ("record_field_bytes", ", \"anything\""),
    ("record_forms", ""),
    ("record_field_names", ""),
    ("record_text_at", ", \"json\", 0"),
    ("record_layout_text", ", \"json\""),
    ("predicate_forms", ""),
    ("predicate_field_names", ""),
    ("predicate_families", ""),
    ("predicate_bands", ""),
    ("predicate_form_keys", ""),
    ("predicate_family_at", ", 0"),
    ("predicate_band_at", ", 0"),
    ("predicate_text_at", ", \"json\", 0"),
];

/// Every group accessor: its name and the arguments after the handle.
const GROUP_ACCESSORS: [(&str, &str); 10] = [
    ("dataset_distance_function", ""),
    ("dataset_facets", ""),
    ("dataset_profile_count", ""),
    ("dataset_profile_names", ""),
    ("matching_profiles", ", \"\""),
    ("dataset_profile_name_at", ", cycle"),
    ("profile_base_count", ", cycle"),
    ("profile_facets", ", cycle"),
    ("profile_partitions", ", \"*\""),
    ("matching_profile_name_at", ", \"*\", cycle"),
];

/// Every registered node that resolves a source string to a facet is
/// in [`ACCESSORS`] with that facet, or in [`RECORD_ACCESSORS`], the
/// facet is one the fixture declares, and every node that resolves one to the dataset group is
/// in [`GROUP_ACCESSORS`], so the parity check below covers an
/// accessor as soon as it is registered.
#[test]
fn every_dataset_accessor_is_checked() {
    for sig in polydat::dsl::registry::registry() {
        match sig.default_resolver {
            Some(DefaultResolver::Facet(_))
                if RECORD_ACCESSORS.iter().any(|(name, _)| *name == sig.name) => {}
            Some(DefaultResolver::Facet(facet)) => {
                assert!(
                    FIXTURE_FACETS.contains(&facet),
                    "{} resolves the {facet} facet, which the fixture lacks",
                    sig.name
                );
                assert!(
                    ACCESSORS
                        .iter()
                        .any(|(name, f, _)| *name == sig.name && *f == facet),
                    "{} resolves the {facet} facet and is not in ACCESSORS",
                    sig.name
                );
            }
            Some(DefaultResolver::Group) => assert!(
                GROUP_ACCESSORS.iter().any(|(name, _)| *name == sig.name),
                "{} resolves the dataset group and is not in GROUP_ACCESSORS",
                sig.name
            ),
            _ => {}
        }
    }
}

/// Every accessor answers the same on a prebuffered handle as on the
/// handle `dataset_open` gives for its own facet, or for a group
/// accessor the handle `dataset_group_open` gives, on every engine,
/// with the handles resolved in the program and passed in as externs,
/// and every engine gives the interpreter's answer. A prebuffered
/// handle names the dataset rather than a facet, and each accessor
/// resolves it to the facet or the group it reads.
#[test]
fn every_accessor_agrees_on_a_prebuffered_and_an_opened_handle() {
    let facet_handle = |facet: &str| format!("f_{facet}");
    let calls = ACCESSORS
        .iter()
        .map(|(name, facet, rest)| (*name, facet_handle(facet), *rest))
        .chain(
            GROUP_ACCESSORS
                .iter()
                .map(|(name, rest)| (*name, "group".to_string(), *rest)),
        );
    let mut body = String::new();
    let mut outputs: Vec<(String, String)> = Vec::new();
    for (name, handle, rest) in calls {
        let (pre, open) = (format!("pre_{name}"), format!("open_{name}"));
        body.push_str(&format!("{pre} := {name}(pre{rest})\n"));
        body.push_str(&format!("{open} := {name}({handle}{rest})\n"));
        outputs.push((pre, open));
    }
    let handles: Vec<(String, String)> = [
        (
            "pre".to_string(),
            format!("dataset_prebuffer(\"{SOURCE}\")"),
        ),
        (
            "group".to_string(),
            format!("dataset_group_open(\"{SOURCE}\")"),
        ),
    ]
    .into_iter()
    .chain(FIXTURE_FACETS.iter().map(|facet| {
        (
            facet_handle(facet),
            format!("dataset_open(\"{SOURCE}\", \"{facet}\")"),
        )
    }))
    .collect();

    let in_program: String = handles
        .iter()
        .map(|(name, call)| format!("{name} := {call}\n"))
        .collect();
    let as_externs: String = handles
        .iter()
        .map(|(name, _)| format!("extern {name}: handle\n"))
        .collect();
    let refs: Vec<(&str, String)> = handles
        .iter()
        .map(|(name, call)| (name.as_str(), call.clone()))
        .collect();
    let externs = opened(&refs);

    use_fixture_catalog();
    for (decls, externs) in [(in_program, Vec::new()), (as_externs, externs)] {
        let src = format!("input cycle: u64\n{decls}{body}");
        let mut oracle = kernel_on(Engine::Interpreter(JitMode::Off), &src, &externs);
        let expected: Vec<Vec<String>> = (0..8)
            .map(|c| {
                oracle.put_coordinates(&[c]);
                outputs
                    .iter()
                    .map(|(_, open)| oracle.pull(open).to_display_string())
                    .collect()
            })
            .collect();
        for engine in engines() {
            let mut k = kernel_on(engine, &src, &externs);
            for (c, answers) in expected.iter().enumerate() {
                k.put_coordinates(&[c as u64]);
                for ((pre, open), answer) in outputs.iter().zip(answers) {
                    assert_eq!(
                        &k.pull(open).to_display_string(),
                        answer,
                        "{engine}: {open} at cycle {c}\n{src}"
                    );
                    assert_eq!(
                        &k.pull(pre).to_display_string(),
                        answer,
                        "{engine}: {pre} at cycle {c}\n{src}"
                    );
                }
            }
        }
    }
}

/// `dataset_prebuffer` over HTTP: prebuffering the remote dataset
/// fetches every one of its facets from the fixture server, and every
/// accessor then reads the prebuffered handle with no further request
/// for facet data, answering as it does on the local fixture.
#[test]
fn a_prebuffered_remote_dataset_reads_from_the_cache() {
    use_fixture_catalog();
    let externs = opened(&[("pre", format!("dataset_prebuffer(\"{REMOTE_SOURCE}\")"))]);
    let prebuffered = facet_requests("tiny");
    for (facet, _) in facet_files() {
        assert!(
            prebuffered.iter().any(|name| name == facet),
            "the prebuffer did not fetch {facet}; it fetched {prebuffered:?}"
        );
    }

    let mut decls = String::from("extern pre: handle\n");
    decls.push_str(&format!("group := dataset_group_open(\"{SOURCE}\")\n"));
    for facet in FIXTURE_FACETS {
        decls.push_str(&format!(
            "f_{facet} := dataset_open(\"{SOURCE}\", \"{facet}\")\n"
        ));
    }
    let calls = ACCESSORS
        .iter()
        .map(|(name, facet, rest)| (*name, format!("f_{facet}"), *rest))
        .chain(
            GROUP_ACCESSORS
                .iter()
                .map(|(name, rest)| (*name, "group".to_string(), *rest)),
        );
    let mut body = String::new();
    let mut outputs: Vec<(String, String)> = Vec::new();
    for (name, local, rest) in calls {
        let (remote_out, local_out) = (format!("remote_{name}"), format!("local_{name}"));
        body.push_str(&format!("{remote_out} := {name}(pre{rest})\n"));
        body.push_str(&format!("{local_out} := {name}({local}{rest})\n"));
        outputs.push((remote_out, local_out));
    }
    let src = format!("input cycle: u64\n{decls}{body}");
    let mut k = kernel_on(Engine::Interpreter(JitMode::Off), &src, &externs);
    for c in 0..8 {
        k.put_coordinates(&[c]);
        for (remote, local) in &outputs {
            assert_eq!(
                k.pull(remote).to_display_string(),
                k.pull(local).to_display_string(),
                "{remote} at cycle {c}\n{src}"
            );
        }
    }
    assert_eq!(
        facet_requests("tiny"),
        prebuffered,
        "a read after the prebuffer went to the server"
    );
}

/// Every accessor reads a remote dataset nothing prebuffered, fetching
/// what it reads from the fixture server, and answers as it does on
/// the local fixture. That includes the variable-length
/// `metadata_results`, which the server publishes with no offset
/// index, so opening it means fetching it first.
#[test]
fn every_accessor_reads_a_remote_dataset_with_no_prebuffer() {
    use_fixture_catalog();
    let mut decls = format!(
        "remote_group := dataset_group_open(\"{REMOTE_OPEN_SOURCE}\")\n\
         group := dataset_group_open(\"{SOURCE}\")\n"
    );
    for facet in FIXTURE_FACETS {
        decls.push_str(&format!(
            "remote_f_{facet} := dataset_open(\"{REMOTE_OPEN_SOURCE}\", \"{facet}\")\n\
             f_{facet} := dataset_open(\"{SOURCE}\", \"{facet}\")\n"
        ));
    }
    let calls = ACCESSORS
        .iter()
        .map(|(name, facet, rest)| (*name, format!("f_{facet}"), *rest))
        .chain(
            GROUP_ACCESSORS
                .iter()
                .map(|(name, rest)| (*name, "group".to_string(), *rest)),
        );
    let mut body = String::new();
    let mut outputs: Vec<(String, String)> = Vec::new();
    for (name, local, rest) in calls {
        let (remote_out, local_out) = (format!("remote_{name}"), format!("local_{name}"));
        body.push_str(&format!("{remote_out} := {name}(remote_{local}{rest})\n"));
        body.push_str(&format!("{local_out} := {name}({local}{rest})\n"));
        outputs.push((remote_out, local_out));
    }
    let src = format!("input cycle: u64\n{decls}{body}");
    let mut k = kernel_on(Engine::Interpreter(JitMode::Off), &src, &[]);
    for c in 0..8 {
        k.put_coordinates(&[c]);
        for (remote, local) in &outputs {
            assert_eq!(
                k.pull(remote).to_display_string(),
                k.pull(local).to_display_string(),
                "{remote} at cycle {c}\n{src}"
            );
        }
    }
    let fetched = facet_requests("open");
    for (facet, _) in facet_files() {
        assert!(
            fetched.iter().any(|name| name == facet),
            "no read fetched {facet}; the server was asked for {fetched:?}"
        );
    }
}

/// A program reading every facet accessor through the source string
/// `source`, and its outputs, one per accessor.
fn every_accessor_of(source: &str) -> (String, Vec<String>) {
    let mut src = String::from("input cycle: u64\n");
    let mut outputs = Vec::new();
    for (name, _, rest) in ACCESSORS {
        let out = format!("out_{name}");
        src.push_str(&format!("{out} := {name}(\"{source}\"{rest})\n"));
        outputs.push(out);
    }
    (src, outputs)
}

/// Every facet accessor of `source` at cycles `0..8`, as display text,
/// read through a kernel compiled for the calling thread.
fn read_every_accessor(source: &str) -> Vec<String> {
    let (src, outputs) = every_accessor_of(source);
    let mut k = compile_interpreter(&src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut answers = Vec::new();
    for c in 0..8 {
        k.put_coordinates(&[c]);
        for out in &outputs {
            answers.push(k.pull_ref(out).to_display_string());
        }
    }
    answers
}

/// Threads compiling programs over a remote dataset no one has opened,
/// all at the same moment, read what the local fixture reads, and
/// between them ask the server for what one thread's open asks for:
/// the opens share one reader per facet rather than each fetching its
/// own.
#[test]
fn threads_opening_a_cold_remote_dataset_share_its_fetches() {
    use_fixture_catalog();
    let expected = read_every_accessor(SOURCE);
    assert_eq!(read_every_accessor(REMOTE_SOLO_SOURCE), expected);
    let mut solo = facet_requests("solo");
    solo.sort();
    assert!(!solo.is_empty(), "the solo open fetched nothing");

    const THREADS: usize = 16;
    let start = Barrier::new(THREADS);
    std::thread::scope(|s| {
        let readers: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    read_every_accessor(REMOTE_HERD_SOURCE)
                })
            })
            .collect();
        for (t, reader) in readers.into_iter().enumerate() {
            assert_eq!(
                reader.join().expect("a reader thread"),
                expected,
                "thread {t}"
            );
        }
    });
    let mut herd = facet_requests("herd");
    herd.sort();
    assert_eq!(
        herd, solo,
        "{THREADS} concurrent opens asked the server for other than one open does"
    );
}

/// Fibers sharing one compiled program, each with a kernel of its own,
/// read at every cycle what one fiber reads there, however their reads
/// interleave.
#[test]
fn fibers_sharing_a_program_read_what_one_fiber_reads() {
    use_fixture_catalog();
    let (src, outputs) = every_accessor_of(SOURCE);
    let program = compile_interpreter(&src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"))
        .program()
        .clone();
    let read = |kernel: &mut dyn Kernel, c: u64| -> Vec<String> {
        kernel.put_coordinates(&[c]);
        outputs
            .iter()
            .map(|out| kernel.pull(out).to_display_string())
            .collect()
    };
    const CYCLES: u64 = 64;
    let mut one = polydat::KernelProgram::create_kernel(program.clone());
    let expected: Vec<Vec<String>> = (0..CYCLES).map(|c| read(one.as_mut(), c)).collect();

    const FIBERS: u64 = 32;
    let start = Barrier::new(FIBERS as usize);
    std::thread::scope(|s| {
        let fibers: Vec<_> = (0..FIBERS)
            .map(|fiber| {
                let (start, read, expected, program) = (&start, &read, &expected, &program);
                s.spawn(move || {
                    let mut kernel = polydat::KernelProgram::create_kernel(program.clone());
                    start.wait();
                    // Each fiber walks the cycles in an order of its own,
                    // yielding now and then so the walks interleave.
                    for i in 0..4 * CYCLES {
                        let c = (i * 7 + fiber) % CYCLES;
                        assert_eq!(
                            read(kernel.as_mut(), c),
                            expected[c as usize],
                            "fiber {fiber} at cycle {c}"
                        );
                        if i % 5 == 0 {
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();
        for fiber in fibers {
            fiber.join().expect("a fiber");
        }
    });
}

/// The vector answers, by output name.
fn vector_answer(out: &str, c: u64) -> String {
    let vec_text = |v: Vec<f32>| Value::VecF32(SliceArc::from_vec(v)).to_display_string();
    match out {
        "base" => vec_text(base_vector(c as usize % METADATA.len())),
        "query" => vec_text(query_vector(c as usize % PREDICATES.len())),
        "base_n" => METADATA.len().to_string(),
        "query_n" => PREDICATES.len().to_string(),
        "dim" => DIM.to_string(),
        other => panic!("no answer for {other}"),
    }
}

const VECTOR_OUTPUTS: [&str; 5] = ["base", "query", "base_n", "query_n", "dim"];

/// The vectors beside the facets: the same catalog path serves the
/// uniform readers, through source strings and through handle externs.
#[test]
fn vector_accessors_read_the_fixture() {
    let src = format!(
        "input cycle: u64\n\
         base := vector_at(\"{SOURCE}\", cycle)\n\
         query := query_vector_at(\"{SOURCE}\", cycle)\n\
         base_n := vector_count(\"{SOURCE}\")\n\
         query_n := query_count(\"{SOURCE}\")\n\
         dim := vector_dim(\"{SOURCE}\")\n"
    );
    check_on_every_engine(&src, &[], &VECTOR_OUTPUTS, 8, vector_answer);
    let externs = opened(&[
        ("b", format!("dataset_open(\"{SOURCE}\", \"base\")")),
        ("q", format!("dataset_open(\"{SOURCE}\", \"query\")")),
    ]);
    let src = "input cycle: u64\n\
               extern b: handle\n\
               extern q: handle\n\
               base := vector_at(b, cycle)\n\
               query := query_vector_at(q, cycle)\n\
               base_n := vector_count(b)\n\
               query_n := query_count(q)\n\
               dim := vector_dim(b)\n";
    check_on_every_engine(src, &externs, &VECTOR_OUTPUTS, 8, vector_answer);
}

/// The ground-truth and metadata-results answers, by output name.
fn ground_truth_answer(out: &str, c: u64) -> String {
    let q = c as usize % PREDICATES.len();
    let f32s = |v: &[f32]| Value::VecF32(SliceArc::from_vec(v.to_vec())).to_display_string();
    let i32s = |v: &[i32]| Value::VecI32(SliceArc::from_vec(v.to_vec())).to_display_string();
    match out {
        "nn" => i32s(&NEIGHBORS[q]),
        "nd" => f32s(&DISTANCES[q]),
        "k" => NEIGHBORS[0].len().to_string(),
        "fnn" | "pre_nn" => i32s(&FILTERED_NEIGHBORS[q]),
        "fnd" | "pre_nd" => f32s(&FILTERED_DISTANCES[q]),
        "post_nn" => i32s(&POSTFILTERED_NEIGHBORS[q]),
        "post_nd" => f32s(&POSTFILTERED_DISTANCES[q]),
        "results" => i32s(METADATA_RESULTS[q]),
        "results_len" => METADATA_RESULTS[q].len().to_string(),
        "results_n" => METADATA_RESULTS.len().to_string(),
        other => panic!("no answer for {other}"),
    }
}

const GROUND_TRUTH_OUTPUTS: [&str; 12] = [
    "nn",
    "nd",
    "k",
    "fnn",
    "fnd",
    "pre_nn",
    "pre_nd",
    "post_nn",
    "post_nd",
    "results",
    "results_len",
    "results_n",
];

/// The ground truth and the metadata results against the constants,
/// through source strings and through handle externs. The query index
/// wraps modulo the record count.
#[test]
fn ground_truth_accessors_read_the_fixture() {
    let src = format!(
        "input cycle: u64\n\
         nn := neighbor_indices_at(\"{SOURCE}\", cycle)\n\
         nd := neighbor_distances_at(\"{SOURCE}\", cycle)\n\
         k := neighbor_count(\"{SOURCE}\")\n\
         fnn := filtered_neighbor_indices_at(\"{SOURCE}\", cycle)\n\
         fnd := filtered_neighbor_distances_at(\"{SOURCE}\", cycle)\n\
         pre_nn := prefiltered_neighbor_indices_at(\"{SOURCE}\", cycle)\n\
         pre_nd := prefiltered_neighbor_distances_at(\"{SOURCE}\", cycle)\n\
         post_nn := postfiltered_neighbor_indices_at(\"{SOURCE}\", cycle)\n\
         post_nd := postfiltered_neighbor_distances_at(\"{SOURCE}\", cycle)\n\
         results := metadata_results_at(\"{SOURCE}\", cycle)\n\
         results_len := metadata_results_len_at(\"{SOURCE}\", cycle)\n\
         results_n := metadata_results_count(\"{SOURCE}\")\n"
    );
    check_on_every_engine(&src, &[], &GROUND_TRUTH_OUTPUTS, 6, ground_truth_answer);
    let externs = opened(&[
        (
            "ni",
            format!("dataset_open(\"{SOURCE}\", \"neighbor_indices\")"),
        ),
        (
            "nd_h",
            format!("dataset_open(\"{SOURCE}\", \"neighbor_distances\")"),
        ),
        (
            "fni",
            format!("dataset_open(\"{SOURCE}\", \"filtered_neighbor_indices\")"),
        ),
        (
            "fnd_h",
            format!("dataset_open(\"{SOURCE}\", \"filtered_neighbor_distances\")"),
        ),
        (
            "mr",
            format!("dataset_open(\"{SOURCE}\", \"metadata_results\")"),
        ),
        (
            "pre_i",
            format!("dataset_open(\"{SOURCE}\", \"prefiltered_neighbor_indices\")"),
        ),
        (
            "pre_d",
            format!("dataset_open(\"{SOURCE}\", \"prefiltered_neighbor_distances\")"),
        ),
        (
            "post_i",
            format!("dataset_open(\"{SOURCE}\", \"postfiltered_neighbor_indices\")"),
        ),
        (
            "post_d",
            format!("dataset_open(\"{SOURCE}\", \"postfiltered_neighbor_distances\")"),
        ),
    ]);
    let src = "input cycle: u64\n\
               extern pre_i: handle\n\
               extern pre_d: handle\n\
               extern post_i: handle\n\
               extern post_d: handle\n\
               pre_nn := prefiltered_neighbor_indices_at(pre_i, cycle)\n\
               pre_nd := prefiltered_neighbor_distances_at(pre_d, cycle)\n\
               post_nn := postfiltered_neighbor_indices_at(post_i, cycle)\n\
               post_nd := postfiltered_neighbor_distances_at(post_d, cycle)\n\
               extern ni: handle\n\
               extern nd_h: handle\n\
               extern fni: handle\n\
               extern fnd_h: handle\n\
               extern mr: handle\n\
               nn := neighbor_indices_at(ni, cycle)\n\
               nd := neighbor_distances_at(nd_h, cycle)\n\
               k := neighbor_count(ni)\n\
               fnn := filtered_neighbor_indices_at(fni, cycle)\n\
               fnd := filtered_neighbor_distances_at(fnd_h, cycle)\n\
               results := metadata_results_at(mr, cycle)\n\
               results_len := metadata_results_len_at(mr, cycle)\n\
               results_n := metadata_results_count(mr)\n";
    check_on_every_engine(src, &externs, &GROUND_TRUTH_OUTPUTS, 6, ground_truth_answer);
}

/// What vectordata's coverage says of each ground-truth facet of the
/// fixture at each depth it holds, as `(facet prefix, k, full rows,
/// empty rows, live entries)`. The unfiltered rows have two neighbors
/// each and the prefiltered rows one; the postfiltered rows are
/// `[0, -1]`, `[-1, -1]` and `[2, -1]`, so one query has no neighbor
/// and none has two.
const COVERAGE: [(&str, u64, u64, u64, u64); 5] = [
    ("neighbor", 1, 3, 0, 3),
    ("neighbor", 2, 3, 0, 6),
    ("prefiltered_neighbor", 1, 3, 0, 3),
    ("postfiltered_neighbor", 1, 2, 1, 2),
    ("postfiltered_neighbor", 2, 0, 1, 2),
];

/// The coverage nodes answer vectordata's coverage of each
/// ground-truth facet, on every engine: a padded row counts its live
/// neighbors only. The ceiling is the live entries over the entries a
/// full facet would hold at that depth.
#[test]
fn ground_truth_coverage_is_what_vectordata_counts() {
    let queries = PREDICATES.len() as u64;
    let mut src = String::from("input cycle: u64\n");
    let mut expected: Vec<(String, String)> = Vec::new();
    for (i, (facet, k, full, empty, live)) in COVERAGE.iter().enumerate() {
        src.push_str(&format!(
            "full_{i} := {facet}_full_rows(\"{SOURCE}\", {k})\n\
             empty_{i} := {facet}_empty_rows(\"{SOURCE}\", {k})\n\
             ceiling_{i} := {facet}_recall_ceiling(\"{SOURCE}\", {k})\n"
        ));
        let ceiling = *live as f64 / (queries * k) as f64;
        expected.push((format!("full_{i}"), full.to_string()));
        expected.push((format!("empty_{i}"), empty.to_string()));
        expected.push((
            format!("ceiling_{i}"),
            Value::F64(ceiling).to_display_string(),
        ));
    }
    let outputs: Vec<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
    check_on_every_engine(&src, &[], &outputs, 2, |out, _| {
        expected
            .iter()
            .find(|(name, _)| name == out)
            .map(|(_, answer)| answer.clone())
            .unwrap_or_else(|| panic!("no answer for {out}"))
    });
}

/// A depth vectordata's coverage cannot answer for, zero or deeper
/// than the facet, is refused with its reason and the node's name, not
/// answered.
#[test]
fn ground_truth_coverage_refuses_a_depth_the_facet_does_not_hold() {
    use_fixture_catalog();
    for k in [0, 3] {
        let src = format!("ceiling := neighbor_recall_ceiling(\"{SOURCE}\", {k})\n");
        let refusal = std::panic::catch_unwind(|| {
            let mut kernel = compile_interpreter(&src, &CompileOptions::default())?;
            Ok::<_, polydat::KernelError>(kernel.pull("ceiling").to_display_string())
        });
        let message = match refusal {
            Ok(Ok(answer)) => panic!("depth {k} answered {answer}"),
            Ok(Err(e)) => e.to_string(),
            Err(panic) => panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default(),
        };
        assert!(
            message.contains("neighbor_recall_ceiling")
                && message.contains(&format!("cannot say how it covers depth {k}")),
            "depth {k}: {message}"
        );
    }
}

/// The live neighbors of each query are its row without the padding,
/// and its live depth their number, on every engine: the unfiltered
/// and prefiltered rows of the fixture are whole, and the postfiltered
/// rows have one, none and one.
#[test]
fn live_neighbors_are_a_row_without_its_padding() {
    let live = |row: &[i32]| -> Vec<i64> {
        row.iter()
            .take_while(|n| **n >= 0)
            .map(|n| i64::from(*n))
            .collect()
    };
    let src = format!(
        "input cycle: u64\n\
         nn := neighbor_live_indices_at(\"{SOURCE}\", cycle)\n\
         nn_n := neighbor_live_depth_at(\"{SOURCE}\", cycle)\n\
         pre := prefiltered_neighbor_live_indices_at(\"{SOURCE}\", cycle)\n\
         pre_n := prefiltered_neighbor_live_depth_at(\"{SOURCE}\", cycle)\n\
         post := postfiltered_neighbor_live_indices_at(\"{SOURCE}\", cycle)\n\
         post_n := postfiltered_neighbor_live_depth_at(\"{SOURCE}\", cycle)\n"
    );
    assert_eq!(
        POSTFILTERED_NEIGHBORS.map(|row| live(&row)),
        [vec![0], vec![], vec![2]],
        "the postfiltered rows hold one, no and one live neighbor"
    );
    check_on_every_engine(
        &src,
        &[],
        &["nn", "nn_n", "pre", "pre_n", "post", "post_n"],
        6,
        |out, c| {
            let q = c as usize % PREDICATES.len();
            let row = match out {
                "nn" | "nn_n" => live(&NEIGHBORS[q]),
                "pre" | "pre_n" => live(&FILTERED_NEIGHBORS[q]),
                "post" | "post_n" => live(&POSTFILTERED_NEIGHBORS[q]),
                other => panic!("no answer for {other}"),
            };
            if out.ends_with("_n") {
                row.len().to_string()
            } else {
                Value::VecI64(SliceArc::from_vec(row)).to_display_string()
            }
        },
    );
}

/// The admitted rows of each query hold exactly the base vectors its
/// predicate admits, on every engine: a set made fresh each cycle
/// answers membership and length through the nodes, and a host that
/// pulls it and keeps it reads the same positions from it. The host
/// reads vectordata's set by matching the value; nothing is downcast.
#[test]
fn the_admitted_rows_hold_what_the_predicate_admits() {
    use polydat::dataset_value::DatasetValue;
    let src = format!(
        "input cycle: u64\n\
         rows := admitted_rows_at(\"{SOURCE}\", cycle)\n\
         n := admitted_rows_len(rows)\n\
         has := admitted_rows_contain(rows, cycle)\n"
    );
    use_fixture_catalog();
    let asm = compile_to_assembler(&src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    assert_eq!(
        asm.output_type("rows"),
        Some(polydat::ast::PortType::AdmittedRows),
        "the wire's type says what it carries"
    );
    for engine in engines() {
        let mut k = kernel_on(engine, &src, &[]);
        let mut kept: Vec<(usize, Value)> = Vec::new();
        for c in 0..(2 * METADATA.len() as u64) {
            k.put_coordinates(&[c]);
            let q = c as usize % PREDICATES.len();
            let admitted = METADATA_RESULTS[q];
            assert_eq!(
                k.pull("n").to_display_string(),
                admitted.len().to_string(),
                "{engine}: n at cycle {c}"
            );
            assert_eq!(
                k.pull("has").to_display_string(),
                admitted.contains(&(c as i32)).to_string(),
                "{engine}: has at cycle {c}"
            );
            kept.push((q, k.pull("rows")));
        }
        // Held past the cycle that made them, as a host holds a set
        // across the operation it checks.
        for (q, value) in &kept {
            let Value::Dataset(DatasetValue::AdmittedRows(set)) = value else {
                panic!("{engine}: rows is {value:?}");
            };
            let admitted: Vec<u64> = METADATA_RESULTS[*q].iter().map(|i| *i as u64).collect();
            assert_eq!(
                set.iter().collect::<Vec<u64>>(),
                admitted,
                "{engine}: query {q}"
            );
            assert_eq!(set.len(), admitted.len(), "{engine}: query {q}");
            assert_eq!(set.is_empty(), admitted.is_empty(), "{engine}: query {q}");
            for base in 0..METADATA.len() as u64 {
                assert_eq!(
                    set.contains(base),
                    admitted.contains(&base),
                    "{engine}: query {q}, base {base}"
                );
            }
        }
    }
}

/// The group answers the fixture's one profile determines, by output
/// name.
fn group_answer(out: &str, _c: u64) -> String {
    match out {
        "distance" => "EUCLIDEAN".to_string(),
        "names" | "matching" | "name_at" | "tier_name" => "default".to_string(),
        "profile_n" | "tiers" => "1".to_string(),
        "base_n" | "tier_end" => METADATA.len().to_string(),
        other => panic!("no answer for {other}"),
    }
}

const GROUP_OUTPUTS: [&str; 9] = [
    "distance",
    "names",
    "matching",
    "name_at",
    "tier_name",
    "profile_n",
    "base_n",
    "tiers",
    "tier_end",
];

/// The group accessors against the fixture's one profile, through a
/// source string, a `dataset_group_open` handle, and a prebuffered
/// handle.
#[test]
fn group_accessors_read_the_fixture() {
    for group in [
        format!("\"{SOURCE}\""),
        format!("dataset_group_open(\"{SOURCE}\")"),
        format!("dataset_prebuffer(\"{SOURCE}\")"),
    ] {
        let src = format!(
            "input cycle: u64\n\
             g := {group}\n\
             distance := dataset_distance_function(g)\n\
             names := dataset_profile_names(g)\n\
             matching := matching_profiles(g, \"\")\n\
             name_at := dataset_profile_name_at(g, cycle)\n\
             tier_name := matching_profile_name_at(g, \"*\", cycle)\n\
             profile_n := dataset_profile_count(g)\n\
             base_n := profile_base_count(g, cycle)\n\
             tiers := partition_count(profile_partitions(g, \"*\"))\n\
             tier_end := end_of(partition_at(profile_partitions(g, \"*\"), 0))\n"
        );
        check_on_every_engine(&src, &[], &GROUP_OUTPUTS, 3, group_answer);
    }
}

/// The checked-in facets are the bytes [`facet_files`] writes.
#[test]
fn the_fixture_is_what_its_generator_writes() {
    let dir = fixture_dir().join("tiny");
    for (name, bytes) in facet_files() {
        let on_disk = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
        assert_eq!(
            on_disk, bytes,
            "{name} differs from its generator; run write_the_fixture"
        );
    }
}

/// Write the fixture's binary facets. Run once after changing the
/// constants above:
/// `cargo nextest run -p polydat --features vectordata --run-ignored only -E 'test(write_the_fixture)'`.
#[test]
#[ignore]
fn write_the_fixture() {
    let dir = fixture_dir().join("tiny");
    std::fs::create_dir_all(&dir).expect("create the fixture directory");
    for (name, bytes) in facet_files() {
        std::fs::write(dir.join(name), bytes).unwrap_or_else(|e| panic!("write {name}: {e}"));
    }
}

/// A node that reads records, on this fixture's scalar metadata and
/// scalar predicates, is refused when the program is built, naming the
/// node that reads a scalar facet.
#[test]
fn a_record_accessor_of_a_scalar_facet_is_refused() {
    use_fixture_catalog();
    for (name, rest) in RECORD_ACCESSORS {
        let src = format!("out := {name}(\"{SOURCE}\"{rest})\n");
        let message = match compile_interpreter(&src, &CompileOptions::default()) {
            Ok(_) => panic!("{name} read a scalar facet as records"),
            Err(e) => e.to_string(),
        };
        let (holds, scalar_node) = if name.starts_with("predicate") {
            ("holds one scalar per query", "predicate_value_at")
        } else {
            ("holds one scalar per base vector", "metadata_value_at")
        };
        assert!(
            message.contains(name) && message.contains(holds) && message.contains(scalar_node),
            "{name}: {message}"
        );
    }
}

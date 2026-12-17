// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Repository tasks, run through the cargo aliases in
//! `.cargo/config.toml`.
//!
//! `cargo ws-check` runs `xtask gate`: every check a release must pass,
//! against the tree as it stands, committed or not. Nothing is
//! versioned or published. The checks of each feature set, of the
//! release profile and of the packaging run as lanes at the same time,
//! each in a build directory of its own, and each check prints its
//! time, so the gate takes as long as its longest lane.
//! `cargo ws-check --quick` runs the same checks but packs the crates
//! without building them from their packages.
//!
//! `cargo xtask perf-guard [--update]` runs the per-cycle drift guard
//! alone ([`perf_guard`]): it builds the release `polydat` binary and
//! holds the instructions per cycle of `polydat perf`'s built-in suite
//! to this host's baseline in `xtask/perf_guard_baseline.json`, one per
//! processor and toolchain, skipping a host with none, or with
//! `--update` records them there as this host's. The gate runs it too,
//! on Linux.
//!
//! `cargo ws-release [bump] [cargo-workspaces options]` runs
//! `xtask release`: it requires a clean `main`, runs the same gate, and
//! then, only when every check passes, runs `cargo ws publish` with the
//! release's fixed options and the ones given
//! (`crates/polydat/docs/guides/releasing.md`). With no bump,
//! `cargo ws publish` asks for the version, offering the next patch,
//! minor and major versions. `--dry-run` passes through to
//! `cargo ws publish`, so a rehearsal is gated the same way.

mod perf_guard;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// One check of the release gate: what it is called and the cargo
/// arguments that run it.
struct Check {
    name: &'static str,
    args: &'static [&'static str],
    /// Set `RUSTDOCFLAGS=-D warnings`, as CI's rustdoc steps do.
    rustdoc_warnings_are_errors: bool,
    /// The check packs each crate and then builds it from its package.
    /// It refuses an uncommitted tree unless told otherwise, so
    /// `cargo ws-check` adds `--allow-dirty` and `cargo ws-release`
    /// does not; it builds in [`PACKAGING_TARGET_DIR`]; and
    /// [`Depth::Quick`] packs without building (`--no-verify`).
    packs_crates: bool,
    /// The check builds the release `polydat` binary and then holds its
    /// instructions per cycle to the recorded baseline
    /// ([`perf_guard::guard`]). It runs on Linux only, where the
    /// instruction counter is, and is skipped elsewhere.
    guards_per_cycle: bool,
}

const fn check(name: &'static str, args: &'static [&'static str]) -> Check {
    Check {
        name,
        args,
        rustdoc_warnings_are_errors: false,
        packs_crates: false,
        guards_per_cycle: false,
    }
}

const fn rustdoc(name: &'static str, args: &'static [&'static str]) -> Check {
    Check {
        name,
        args,
        rustdoc_warnings_are_errors: true,
        packs_crates: false,
        guards_per_cycle: false,
    }
}

const fn packaging(name: &'static str, args: &'static [&'static str]) -> Check {
    Check {
        name,
        args,
        rustdoc_warnings_are_errors: false,
        packs_crates: true,
        guards_per_cycle: false,
    }
}

/// The cargo arguments that build the binary the drift guard measures.
const RELEASE_BINARY: &[&str] = &["build", "--release", "-p", "polydat", "--bin", "polydat"];

const fn drift_guard(name: &'static str) -> Check {
    Check {
        name,
        args: RELEASE_BINARY,
        rustdoc_warnings_are_errors: false,
        packs_crates: false,
        guards_per_cycle: true,
    }
}

/// Checks that build in one directory, so cargo's lock on it runs them
/// one after another. Lanes build in directories of their own and run
/// at the same time.
struct Lane {
    name: &'static str,
    /// The build directory, relative to the workspace root; `None` is
    /// the workspace's own `target`.
    target_dir: Option<&'static str>,
    checks: &'static [Check],
}

/// The check every lane waits for: it reads no build, takes a second,
/// and a tree it refuses is not worth building three ways.
const FORMAT: Check = check("rustfmt", &["fmt", "--all", "--check"]);

/// The release gate: the steps of `.github/workflows/test.yml`, for
/// the three feature sets CI covers, the rustdoc examples, the release
/// build with the per-cycle drift guard, and the packaging of every
/// published crate.
///
/// Each feature set is a lane with a build directory of its own, since
/// cargo holds one lock on a build directory and three feature sets in
/// one directory would wait on each other; the release profile and the
/// packaging build have directories of their own too. So the gate takes
/// as long as its longest lane, not the sum of all of them, and no
/// check is run twice.
const LANES: &[Lane] = &[
    Lane {
        name: "all features",
        target_dir: None,
        checks: &[
            check(
                "clippy (all features)",
                &[
                    "clippy",
                    "--workspace",
                    "--all-features",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
            rustdoc(
                "rustdoc (all features)",
                &["doc", "--workspace", "--no-deps", "--all-features"],
            ),
            check(
                "tests (all features)",
                &[
                    "nextest",
                    "run",
                    "--workspace",
                    "--all-features",
                    "--profile",
                    "ci",
                ],
            ),
            check(
                "doc examples",
                &["test", "--doc", "--workspace", "--all-features"],
            ),
            check(
                "node attribute diagnostics",
                &[
                    "nextest",
                    "run",
                    "-p",
                    "polydat",
                    "--all-features",
                    "--test",
                    "suite",
                    "--run-ignored",
                    "ignored-only",
                    "ui::",
                ],
            ),
        ],
    },
    Lane {
        name: "default features",
        target_dir: Some("target/gate-default-features"),
        checks: &[
            check(
                "clippy (default features)",
                &[
                    "clippy",
                    "--workspace",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
            rustdoc(
                "rustdoc (default features)",
                &["doc", "--workspace", "--no-deps"],
            ),
            check(
                "tests (default features)",
                &["nextest", "run", "--workspace", "--profile", "ci"],
            ),
        ],
    },
    Lane {
        name: "no default features",
        target_dir: Some("target/gate-no-default-features"),
        checks: &[
            check(
                "clippy (no default features)",
                &[
                    "clippy",
                    "--workspace",
                    "--no-default-features",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
            ),
            rustdoc(
                "rustdoc (no default features)",
                &["doc", "--workspace", "--no-deps", "--no-default-features"],
            ),
            // With the `cli` feature, so the tests that drive the
            // `polydat` binary run the interpreter-only one this lane
            // builds: without it the binary is not built, and they
            // would find whichever another feature set left behind.
            check(
                "tests (no default features)",
                &[
                    "nextest",
                    "run",
                    "--workspace",
                    "--no-default-features",
                    "--features",
                    "polydat/cli",
                    "--profile",
                    "ci",
                ],
            ),
        ],
    },
    // The release profile builds beside the debug one in the workspace's
    // `target`, under a lock of its own. The lane ends by building the
    // binary the drift guard measures, so [`DRIFT_GUARD`] has it ready.
    Lane {
        name: "release",
        target_dir: None,
        checks: &[
            check(
                "release build",
                &[
                    "check",
                    "--release",
                    "--workspace",
                    "--all-features",
                    "--all-targets",
                ],
            ),
            check("release binary", RELEASE_BINARY),
        ],
    },
    // Each published crate, packed as crates.io will receive it and
    // built from that package alone with its own default features: the
    // one check that catches a file missing from a package (the
    // documentation and `AGENTS.md` ship in `polydat`'s), a feature
    // that compiles only because another member turned it on, and a
    // requirement that does not resolve. `Depth::Quick` keeps the
    // packing and leaves the build to the full gate.
    Lane {
        name: "packaging",
        target_dir: None,
        checks: &[packaging(
            "packaging",
            &["package", "--workspace", "--exclude", "xtask"],
        )],
    },
];

/// The check that runs alone, after every lane has passed: it counts
/// instructions per cycle, and a count taken while the lanes build and
/// test on every core has read a few percent high on the rungs that
/// take a lock.
const DRIFT_GUARD: Check = drift_guard("per-cycle drift guard");

/// Where each check's output is kept, relative to the workspace root:
/// the lanes run at once, so a check writes to a file of its own and
/// the gate prints one line as it finishes, and the file of one that
/// fails.
const LOG_DIR: &str = "target/gate-logs";

/// The crates a release publishes, in dependency order: the members
/// the packaging check packs.
const PUBLISHED: &[&str] = &[
    "polydat-derive",
    "polydat-grammar",
    "polydat-core",
    "polydat-nodes",
    "polydat",
];

/// Where the packaging check builds, relative to the workspace root: a
/// build directory of its own, so that building the crates from their
/// packages, where each is a registry dependency of the next, leaves
/// the ordinary build cache as it was.
const PACKAGING_TARGET_DIR: &str = "target/packaging-gate";

/// The options every release passes to `cargo ws publish`: version
/// every crate together (`--force '*'`, `--all`), pin the internal
/// requirements to the released version (`--exact`), and release only
/// from `main`.
const PUBLISH: &[&str] = &[
    "ws",
    "publish",
    "--force",
    "*",
    "--all",
    "--exact",
    "--allow-branch",
    RELEASE_BRANCH,
];

/// The only branch a release is made from.
const RELEASE_BRANCH: &str = "main";

const USAGE: &str = "usage:
  cargo ws-check [--quick]
      run the release gate against the tree as it stands; --quick packs
      the crates without building them from their packages
  cargo xtask perf-guard [--update]
      hold the instructions per cycle of `polydat perf`'s built-in suite
      to this host's baseline in xtask/perf_guard_baseline.json (skipped
      for a host it has none for); --update records this host's there
  cargo ws-release [patch|minor|major|custom X.Y.Z] [cargo-workspaces options]
      require a clean main, run the release gate, then publish";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = workspace_root();
    let passed = match args.split_first() {
        Some((task, [])) if task == "gate" => gate(&root, Tree::AsItStands, Depth::Full),
        Some((task, [flag])) if task == "gate" && flag == "--quick" => {
            gate(&root, Tree::AsItStands, Depth::Quick)
        }
        Some((task, rest)) if task == "release" => release(&root, rest),
        Some((task, [])) if task == "perf-guard" => drift(&root, false),
        Some((task, [flag])) if task == "perf-guard" && flag == "--update" => drift(&root, true),
        _ => {
            eprintln!("{USAGE}");
            false
        }
    };
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// What the gate may assume about the working tree.
#[derive(Clone, Copy, PartialEq)]
enum Tree {
    /// `cargo ws-check`: whatever is on disk, committed or not.
    AsItStands,
    /// `cargo ws-release`: already verified clean.
    Clean,
}

/// How much of the gate runs.
#[derive(Clone, Copy, PartialEq)]
enum Depth {
    /// Everything; the only depth a release is cut at.
    Full,
    /// `cargo ws-check --quick`: every check, but the crates are packed
    /// without being built from their packages.
    Quick,
}

/// Run [`FORMAT`], then every lane of [`LANES`] at once, each lane's
/// checks in order, then [`DRIFT_GUARD`] alone. A lane stops at its first failing check, and the
/// other lanes stop before their next one. Each check's time is
/// printed as it finishes. Returns whether all of them passed.
fn gate(root: &Path, tree: Tree, depth: Depth) -> bool {
    let started = Instant::now();
    let total = 2 + LANES.iter().map(|lane| lane.checks.len()).sum::<usize>();
    let logs = root.join(LOG_DIR);
    if let Err(e) = std::fs::create_dir_all(&logs) {
        eprintln!("could not create {}: {e}", logs.display());
        return false;
    }
    eprintln!("==> release gate: {total} checks in {} lanes", LANES.len());
    if !run_check(root, &logs, "format", None, &FORMAT, tree, depth) {
        eprintln!("\nthe release gate failed at: {}", FORMAT.name);
        return false;
    }
    let failed = AtomicBool::new(false);
    let failures: Vec<&str> = std::thread::scope(|scope| {
        let lanes: Vec<_> = LANES
            .iter()
            .map(|lane| {
                let (failed, logs) = (&failed, &logs);
                scope.spawn(move || {
                    for check in lane.checks {
                        if failed.load(Ordering::Relaxed) {
                            return None;
                        }
                        if !run_check(root, logs, lane.name, lane.target_dir, check, tree, depth) {
                            failed.store(true, Ordering::Relaxed);
                            return Some(check.name);
                        }
                    }
                    None
                })
            })
            .collect();
        lanes
            .into_iter()
            .filter_map(|lane| lane.join().expect("a lane does not panic"))
            .collect()
    });
    if !failures.is_empty() {
        eprintln!(
            "\nthe release gate failed at: {} (after {})",
            failures.join(", "),
            minutes(started.elapsed())
        );
        return false;
    }
    if !run_check(root, &logs, "alone", None, &DRIFT_GUARD, tree, depth) {
        eprintln!("\nthe release gate failed at: {}", DRIFT_GUARD.name);
        return false;
    }
    let took = minutes(started.elapsed());
    match depth {
        Depth::Full => eprintln!("\n==> release gate passed ({total} checks) in {took}"),
        Depth::Quick => eprintln!(
            "\n==> release gate passed ({total} checks; quick: the packed crates were not built) in {took}"
        ),
    }
    true
}

/// Run one check with its output in a file of [`LOG_DIR`], print its
/// outcome and its time on one line, and the file when it fails.
/// Returns whether it passed.
fn run_check(
    root: &Path,
    logs: &Path,
    lane: &str,
    target_dir: Option<&str>,
    check: &Check,
    tree: Tree,
    depth: Depth,
) -> bool {
    let started = Instant::now();
    let log = logs.join(format!("{}.log", check.name.replace([' ', '(', ')'], "-")));
    let passed = if check.guards_per_cycle {
        // The guard prints its own table, which is the point of it.
        drift(root, false)
    } else {
        let mut command = cargo(root);
        command.args(check.args);
        if let Some(dir) = target_dir {
            command.env("CARGO_TARGET_DIR", root.join(dir));
        }
        let prepared = !check.packs_crates || prepare_packaging(root, &mut command, tree, depth);
        if check.rustdoc_warnings_are_errors {
            command.env("RUSTDOCFLAGS", "-D warnings");
        }
        prepared && succeeds_quietly(&mut command, &log)
    };
    eprintln!(
        "==> [{lane}] {}: {} in {}",
        check.name,
        if passed { "ok" } else { "FAILED" },
        minutes(started.elapsed())
    );
    if !passed && !check.guards_per_cycle {
        match std::fs::read_to_string(&log) {
            Ok(output) => eprintln!("{output}\n(the output above is {})", log.display()),
            Err(e) => eprintln!("could not read {}: {e}", log.display()),
        }
    }
    passed
}

/// Give the packaging check its options: `--allow-dirty` for a tree as
/// it stands, `--no-verify` for [`Depth::Quick`], and otherwise the
/// build directory of its own, cleared of this workspace's crates.
/// Returns whether the directory was made ready.
fn prepare_packaging(root: &Path, command: &mut Command, tree: Tree, depth: Depth) -> bool {
    if tree == Tree::AsItStands {
        command.arg("--allow-dirty");
    }
    match depth {
        Depth::Quick => {
            command.arg("--no-verify");
            true
        }
        Depth::Full => {
            command
                .arg("--target-dir")
                .arg(root.join(PACKAGING_TARGET_DIR));
            discard_packed_member_builds(root)
        }
    }
}

/// A duration as the gate prints it: `1m23s`, or `45s`.
fn minutes(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    if seconds >= 60 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

/// The cache directory tag (<https://bford.info/cachedir/>) cargo
/// writes into its own target directories and requires before it
/// cleans one.
const CACHEDIR_TAG: &str = "Signature: 8a477f597d28d172789f06886806bc55\n\
# This file is a cache directory tag created by polydat's xtask, for cargo.\n\
# For information about cache directory tags see https://bford.info/cachedir/\n";

/// Have cargo remove what an earlier packaging check built of this
/// workspace's own crates, so this one builds them from the packages it
/// has just made, and discard the sources cargo unpacked of them
/// ([`discard_unpacked_members`]). Returns whether both were done.
///
/// The check compiles each packed crate against the other packed crates
/// as registry dependencies, and cargo takes a registry crate of a
/// given version to be immutable: once `polydat-core 0.12.0` is built
/// in [`PACKAGING_TARGET_DIR`], it is not rebuilt however its source
/// has changed since. Between releases the version does not move while
/// the source does, so a crate that uses something new in a sibling
/// would be checked against the sibling as it was at the first check
/// after the last version bump. Third-party dependencies are left:
/// their versions do identify them.
fn discard_packed_member_builds(root: &Path) -> bool {
    let target = root.join(PACKAGING_TARGET_DIR);
    if !target.is_dir() {
        return true;
    }
    // `cargo clean` removes nothing from a directory that is not
    // tagged as a cache, and `cargo package --target-dir` builds into
    // one without tagging it.
    let tag = target.join("CACHEDIR.TAG");
    if !tag.is_file()
        && let Err(e) = std::fs::write(&tag, CACHEDIR_TAG)
    {
        eprintln!("could not write {}: {e}", tag.display());
        return false;
    }
    let mut command = cargo(root);
    command.arg("clean").arg("--target-dir").arg(&target);
    for name in PUBLISHED {
        command.arg("-p").arg(name);
    }
    succeeds(&mut command) && discard_unpacked_members()
}

/// Remove the sources cargo unpacked from the packaging check's
/// temporary registry, so this check reads the packages it has just
/// made. Returns whether every one was removed.
///
/// `cargo package` verifies a crate against its packed siblings through
/// a temporary local registry, and cargo unpacks each registry crate
/// once, into `$CARGO_HOME/registry/src/<registry>/<name>-<version>`,
/// and never again while that directory is there: it takes a registry
/// crate of a given version to be immutable. Between releases the
/// version does not move while the source does, so without this a crate
/// that uses something new in a sibling is compiled against the sibling
/// as it was unpacked by the first check after the last version bump,
/// whatever [`discard_packed_member_builds`] removes from the build.
///
/// The temporary registry has no host, so its directory under
/// `registry/src` is named `-<hash>`; a real registry's begins with its
/// host (`index.crates.io-…`). Only this workspace's own crates are
/// removed from such a directory, and only those.
fn discard_unpacked_members() -> bool {
    let Some(cargo_home) = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")))
    else {
        return true;
    };
    let Ok(registries) = std::fs::read_dir(cargo_home.join("registry").join("src")) else {
        return true;
    };
    let mut removed_all = true;
    for registry in registries.flatten() {
        if !registry.file_name().to_string_lossy().starts_with('-') {
            continue;
        }
        let Ok(crates) = std::fs::read_dir(registry.path()) else {
            continue;
        };
        for unpacked in crates.flatten() {
            let file_name = unpacked.file_name();
            let name = file_name.to_string_lossy();
            let is_member = PUBLISHED.iter().any(|member| {
                name.strip_prefix(member)
                    .and_then(|rest| rest.strip_prefix('-'))
                    .is_some_and(|version| version.starts_with(|c: char| c.is_ascii_digit()))
            });
            if !is_member {
                continue;
            }
            if let Err(e) = std::fs::remove_dir_all(unpacked.path()) {
                eprintln!("could not remove {}: {e}", unpacked.path().display());
                removed_all = false;
            }
        }
    }
    removed_all
}

/// The drift guard: build the release `polydat` binary and hold its
/// instructions per cycle to the baseline, or with `update` record
/// them. Skipped, and passing, where there is no instruction counter;
/// returns whether it held.
fn drift(root: &Path, update: bool) -> bool {
    if !cfg!(target_os = "linux") {
        eprintln!("skipped: the drift guard counts instructions with Linux's perf_event");
        return true;
    }
    if !succeeds(cargo(root).args(RELEASE_BINARY)) {
        return false;
    }
    match perf_guard::guard(root, &perf_guard::release_binary(root), update) {
        perf_guard::Outcome::Held => true,
        perf_guard::Outcome::Skipped(why) => {
            eprintln!("skipped: {why}");
            true
        }
        perf_guard::Outcome::Failed(why) => {
            eprintln!("{why}");
            false
        }
    }
}

/// Require a clean `main`, run the gate, then publish with
/// `publish_args` after the fixed options. With no `publish_args`,
/// `cargo ws publish` prompts for the version on the terminal this task
/// inherits.
fn release(root: &Path, publish_args: &[String]) -> bool {
    // `cargo ws publish` refuses a dirty tree and any branch but main
    // itself; asking first means the refusal comes before the gate has
    // run, not after it.
    if let Err(reason) = releasable_tree(root) {
        eprintln!("cargo ws-release: {reason}; nothing was checked, versioned or published");
        return false;
    }
    if !gate(root, Tree::Clean, Depth::Full) {
        eprintln!("cargo ws-release: nothing was versioned or published");
        return false;
    }
    eprintln!("\n==> running cargo ws publish {}", publish_args.join(" "));
    let mut command = cargo(root);
    command.args(PUBLISH).args(publish_args);
    succeeds(&mut command)
}

/// Whether the working tree is one a release can be cut from: on
/// [`RELEASE_BRANCH`] with nothing uncommitted. The error says which of
/// the two it is not.
fn releasable_tree(root: &Path) -> Result<(), String> {
    let branch = git(root, &["branch", "--show-current"])?;
    if branch != RELEASE_BRANCH {
        return Err(format!(
            "a release is cut from {RELEASE_BRANCH}, and this is {}",
            if branch.is_empty() {
                "a detached HEAD"
            } else {
                branch.as_str()
            }
        ));
    }
    let uncommitted = git(root, &["status", "--porcelain"])?;
    if !uncommitted.is_empty() {
        return Err(format!(
            "the working tree has uncommitted changes:\n{uncommitted}\ncommit them first \
             (`cargo ws-check` runs the gate without this requirement)"
        ));
    }
    Ok(())
}

/// The trimmed standard output of a read-only `git` query in `root`.
fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .map_err(|e| format!("could not run git {}: {e}", args.join(" ")))?;
    if !output.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The cargo that runs this task, so the gate builds with the same
/// toolchain, in the workspace root.
fn cargo(root: &Path) -> Command {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command.current_dir(root);
    command
}

/// Whether `command` ran and exited successfully; a command that
/// cannot start, such as a missing `cargo nextest`, fails by name.
fn succeeds(command: &mut Command) -> bool {
    match command.status() {
        Ok(status) => status.success(),
        Err(e) => {
            eprintln!("could not run {command:?}: {e}");
            false
        }
    }
}

/// Whether `command` ran and exited successfully, with what it wrote
/// in the file `log`, replacing what was there.
fn succeeds_quietly(command: &mut Command, log: &Path) -> bool {
    let files = std::fs::File::create(log).and_then(|out| Ok((out.try_clone()?, out)));
    let (out, err) = match files {
        Ok(files) => files,
        Err(e) => {
            eprintln!("could not write {}: {e}", log.display());
            return false;
        }
    };
    command
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    succeeds(command)
}

/// The workspace root: the directory above this crate's.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace root")
        .to_path_buf()
}

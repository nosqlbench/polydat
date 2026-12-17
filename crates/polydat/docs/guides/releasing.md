---
type: guide
title: Releasing polydat
description: How a release chooses its version, the porting guide every minor release ships, the release gate that `cargo ws-check` and `cargo ws-release` run, and the steps of a release, including raising the internal dependency requirements so a host's lockfile picks up every crate the release publishes.
tags: [release]
---

# Releasing polydat

A release publishes the crates that changed since the last one, with
`cargo-workspaces`, which bumps their versions, tags the release, and
records it as a `Release <version>` commit listing each crate it
published. The facade `polydat` re-exports the other crates, and a host
depends on the facade alone, so a release is correct only when the
facade it publishes requires the versions of the other crates it was
built and tested with.

## Which version a release takes

A release that contains any breaking change bumps the minor version
(0.x.0). A patch release (0.x.y) carries only compatible fixes: a host
that updates to it compiles unchanged, and its behavior changes only by
the corrections the release names. A change is breaking when a host
that compiled against the previous release stops compiling, or when a
program or call that succeeded gives a different result for a reason
other than a named correction.

Every minor release ships a porting guide,
`guides/porting_to_X_Y_0.md`, that lists every change a host sees since
the previous minor release, patch releases included, in the structure
of the existing guides: what stops compiling and its fix, what changes
quietly, the new capabilities, and the known issues.

## Why the requirements must be raised

The root `Cargo.toml` declares every internal crate once, under
`[workspace.dependencies]`, with a path and a version requirement.
Cargo reads a requirement such as `version = "0.5.0"` as "any
compatible 0.5 version", so a host whose lockfile already holds
`polydat-core` 0.5.2 keeps it when it updates to a facade 0.5.3 that
declares that requirement. The host then runs the new facade over the
old runtime, without the fixes that the release carried in the
runtime. A requirement that names the newest published version of its
crate makes Cargo move the host's lockfile to that version.

## The release gate

Two cargo aliases (`.cargo/config.toml`) run the `xtask` crate at the
workspace root, and `xtask/src/main.rs` holds the list of checks:

```sh
cargo ws-check              # the checks alone, against the tree as it stands
cargo ws-check --quick      # the same, without building the packed crates
cargo ws-release            # clean main -> checks -> version, tag, publish
```

`cargo ws-check` runs the gate on whatever is on disk, committed or
not, and versions and publishes nothing, so it is how to find out
whether work in progress is releasable. `cargo ws-release` first
requires that the branch is `main` and that nothing is uncommitted, so
what was checked is exactly what is tagged, and it always runs the full
gate. Both run the same checks, in this order, and stop at the first
that fails. A check whose tool is missing (`cargo-nextest`) fails by
name; nothing is skipped but the drift guard where it cannot count.

1. **rustfmt**: `cargo fmt --all --check`.
2. **clippy**: `cargo clippy --workspace --all-targets -- -D warnings`,
   with default features, `--no-default-features` and `--all-features`.
3. **rustdoc**: `cargo doc --workspace --no-deps` with
   `RUSTDOCFLAGS=-D warnings`, with the same three feature sets.
4. **tests**: `cargo nextest run --workspace --profile ci` with the
   same three feature sets, which includes the node reference and the
   engine matrix checked against the whole library.
5. **doc examples**: `cargo test --doc --workspace --all-features`, the
   rustdoc examples, which nextest does not run.
6. **release build**:
   `cargo check --release --workspace --all-features --all-targets`.
7. **node attribute diagnostics**: the `ui::` tests, run with
   `--run-ignored ignored-only`.
8. **per-cycle drift guard**: `cargo build --release -p polydat --bin
   polydat`, then the instructions per cycle of `polydat perf`'s
   built-in suite held within 0.15% to the baseline
   `xtask/perf_guard_baseline.json` holds for this host's processor and
   toolchain (`cargo xtask perf-guard`, [performance.md](performance.md),
   "The drift guard"). Linux only, where the instruction counter is; it
   is skipped, saying why, on another system, where the kernel refuses
   the counter, and on a host the file has no baseline for. A change
   that means to move a count records it with `cargo xtask perf-guard
   --update`, which records this host's baseline and keeps the others,
   and commits the file.
9. **packaging**: `cargo package --workspace --exclude xtask`. Each
   published crate is packed as crates.io will receive it and built
   from that package alone, with its own default features. This is the
   only check that catches a file missing from a package (the
   documentation and `AGENTS.md` ship in `polydat`'s), a feature that
   compiles only because another workspace member turned it on, and a
   requirement that does not resolve. It builds in a directory of its
   own, `target/packaging-gate`, and leaves the ordinary build cache
   alone.

`cargo ws-check --quick` runs every check but shortens the last: it
packs the crates, which still checks each manifest, each package's
file list and that every requirement resolves, and does not build them
from their packages. That build shares nothing with the other checks,
so it is the slowest of them.

CI (`.github/workflows/test.yml`) runs checks 1 to 7 on every push, on
five platforms. It does not run the drift guard, whose baselines are
counts on the machines that recorded them, or the packaging check.

The superfuzzers (`superfuzz_for_syntax`, `superfuzz_statement_syntax`,
`superfuzz_tile_syntax`, `conversion_superfuzz`, `superfuzz_sampler`)
are ignored tests outside the gate. Run on their own they take their
covering tier: every value and every pair of values of their
dimensions, by design, each combination on every engine and provenance
mode, with no time budget. Before a release, run the deep tier, the
covering set and then random combinations from a printed seed:

```text
SUPERFUZZ_MODE=deep SUPERFUZZ_MAX_SECONDS=420 cargo nextest run -p polydat --all-features \
  --run-ignored ignored-only --no-capture -E 'test(superfuzz) | test(conversion_superfuzz)'
```

A failing combination prints the `SUPERFUZZ_FOCUS` that replays it
alone. `tests/common/superfuzz.rs` describes the tiers, the focus mode
and the rest of the environment.

## Steps

1. **Write the porting guide** (a minor release only). Write
   `crates/polydat/docs/guides/porting_to_X_Y_0.md`, add it to the
   Guides list in `crates/polydat/docs/README.md`, newest first,
   regenerate the indexes with `ct okf gen-index --recursive`, set the
   READMEs' install lines to `X.Y`, and commit it. From the guide's
   commit on, the tree is the X.Y.0 release in the making, and the
   README test requires the install lines to name it, so they are
   right before the release bumps the version and after.
2. **Run the engine ladder** after a change to the closure-tier,
   native, or pure-native evaluation loops, against a same-hour
   baseline ([Engine-ladder performance](performance.md)). The release
   gate does not run it.
3. **Check.** `cargo ws-check` runs the release gate on the tree as
   it stands, before anything is committed for the release.
4. **Release.** From a clean `main`, run `cargo ws-release`. It refuses
   any other branch and an uncommitted change before it checks
   anything. Once the gate passes it asks for the version, offering the
   next patch, minor and major versions: the minor version for a
   release with a breaking change, the patch version otherwise.
   `cargo ws-release minor`, `patch` or `custom X.Y.Z` names it
   instead; add `--dry-run` to rehearse it. After the gate it runs
   `cargo ws publish --force '*' --all --exact --allow-branch main`
   with the options given. That versions every crate together, at the
   version the workspace inherits; raises every internal requirement
   under `[workspace.dependencies]` to that version, exactly
   (`--exact`); commits `Release <version>`, tags it, and pushes both;
   and publishes the crates in dependency order: `polydat-derive`,
   `polydat-grammar`, `polydat-core`, `polydat-nodes`, `polydat`.
   `xtask` is versioned with them and never published.
5. **If a publish stops** on a crate whose dependency crates.io does
   not list yet (`failed to select a version for the requirement`),
   the index has not caught up with the crate published just before
   it; wait a minute and publish the rest with `cargo publish -p
   <crate>`, in the same order.
6. **Verify from a host's side.** In a project that already depends on
   polydat, run `cargo update -p polydat` and then `cargo tree -i
   polydat-core`; every internal crate must resolve to the version this
   release published or, for a crate it did not publish, to that
   crate's newest published version.

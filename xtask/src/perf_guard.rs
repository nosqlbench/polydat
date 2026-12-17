// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `cargo xtask perf-guard`: the per-cycle drift guard.
//!
//! Several per-cycle fixes rest on how this toolchain inlines a few
//! functions (a hint on `begin_epoch`, a cone's catch kept out of line,
//! one match in `write_held`), and nothing in the tests would notice if
//! a toolchain or a change undid one: every engine would still agree,
//! just more slowly. The guard measures what that would move, the
//! user-space instructions per cycle of `polydat perf`'s built-in suite
//! (the engine ladder, the conversions, the folds over list sources,
//! the folds over sources that move every cycle, the folds that filter
//! with a `where` predicate and the reads of `shared` registers,
//! on every engine), and fails
//! when one rises above the baseline recorded in [`BASELINE`] by more
//! than [`TOLERANCE_PERCENT`].
//!
//! It counts instructions, not time: `polydat perf` reads the thread's
//! instruction counter (`perf_event`) around its measured batches, and
//! that count repeats to the instruction from round to round and run to
//! run of one build on one machine, where a time moves by percents with
//! the machine's load. So the check is exact enough to gate a release
//! on, and it needs `perf_event`: on a system other than Linux, or where
//! the kernel refuses the counter (a container, a
//! `kernel.perf_event_paranoid` above 2), it is skipped, saying so.
//!
//! A count belongs to the processor and the toolchain it was taken with,
//! either of which moves it by itself, so [`BASELINE`] keeps one baseline
//! per processor and toolchain, and the tree is held to the one of the
//! host it runs on. Where there is none for this host the guard is
//! skipped, saying so. `cargo xtask perf-guard --update` records the
//! counts of the tree as it stands as this host's baseline, and keeps
//! every other host's (crates/polydat/docs/guides/performance.md, "The
//! drift guard").

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The baseline, relative to the workspace root.
pub const BASELINE: &str = "xtask/perf_guard_baseline.json";

/// How far a rung's instructions per cycle may rise above its baseline,
/// in percent, before the guard fails.
///
/// The counts of one build repeat exactly, round to round and run to
/// run, so the tolerance does not absorb measurement noise; it absorbs
/// the instruction or two that a change elsewhere can move without
/// making a cycle do more (a branch laid out the other way), and
/// nothing larger. What the guard exists to catch is larger: with
/// `begin_epoch`'s `#[inline(always)]` taken off, measured with this
/// toolchain, the ladder's native rung rose by 5 instructions per
/// cycle (+0.48%) and its closure rung by 5 (+0.21%). Fifteen
/// hundredths of a percent is 1.4 to 3.6 instructions on the rungs of
/// the built-in suite, so one lost inlining fails every rung it
/// reaches.
pub const TOLERANCE_PERCENT: f64 = 0.15;

/// The `polydat perf` arguments the guard measures with: the built-in
/// suite, one short round (a count needs no more), the default
/// provenance and cones. The warmup is long enough for the folds'
/// interpreter rung to settle: after 50 ms it measured one of two
/// counts 1.5% apart from run to run, after 400 ms the same count to
/// within 0.03%.
const PERF_ARGS: &[&str] = &[
    "perf",
    "--round-json",
    "--warmup-ms",
    "400",
    "--measure-ms",
    "100",
];

/// A recorded baseline: where it was taken, and each rung's
/// instructions per cycle, by `group/engine`.
struct Baseline {
    toolchain: String,
    cpu: String,
    rungs: BTreeMap<String, f64>,
}

impl Baseline {
    /// Whether the baseline was taken on the processor and with the
    /// toolchain of `here`.
    fn is_of(&self, here: &Baseline) -> bool {
        self.cpu == here.cpu && self.toolchain == here.toolchain
    }

    fn from_json(json: &serde_json::Value) -> Result<Baseline, String> {
        let field = |name: &str| {
            json[name]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("a baseline has no `{name}`"))
        };
        let rungs = json["instructions_per_cycle"]
            .as_object()
            .ok_or("a baseline has no `instructions_per_cycle` object")?
            .iter()
            .filter_map(|(k, v)| v.as_f64().map(|v| (k.clone(), v)))
            .collect();
        Ok(Baseline {
            toolchain: field("toolchain")?,
            cpu: field("cpu")?,
            rungs,
        })
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "cpu": self.cpu,
            "toolchain": self.toolchain,
            "instructions_per_cycle": self.rungs,
        })
    }
}

/// Every recorded baseline, one per processor and toolchain, in the
/// order of their processor and toolchain.
struct Baselines {
    hosts: Vec<Baseline>,
}

impl Baselines {
    /// The baselines of the file at `path`; none for a file that is not
    /// there yet.
    fn read(path: &Path) -> Result<Baselines, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Baselines { hosts: Vec::new() });
            }
            Err(e) => return Err(format!("cannot read the baseline {}: {e}", path.display())),
        };
        Self::parse(&text).map_err(|e| format!("the baseline {}: {e}", path.display()))
    }

    fn parse(text: &str) -> Result<Baselines, String> {
        let json: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
        let hosts = json["baselines"]
            .as_array()
            .ok_or("no `baselines` array")?
            .iter()
            .map(Baseline::from_json)
            .collect::<Result<_, _>>()?;
        Ok(Baselines { hosts })
    }

    fn text(&self) -> String {
        let json = serde_json::json!({
            "about": "User-space instructions per cycle of `polydat perf`'s built-in suite, by \
                      group/engine, one baseline per processor and toolchain, which `cargo \
                      xtask perf-guard` holds the tree to on that host; `cargo xtask perf-guard \
                      --update` records this host's again \
                      (crates/polydat/docs/guides/performance.md, \"The drift guard\").",
            "baselines": self.hosts.iter().map(Baseline::to_json).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&json).expect("a baseline is JSON") + "\n"
    }

    fn write(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.text())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))
    }

    /// The baseline of the processor and toolchain of `here`.
    fn of(&self, here: &Baseline) -> Option<&Baseline> {
        self.hosts.iter().find(|b| b.is_of(here))
    }

    /// Record `here` as its host's baseline, in place of the one there
    /// was, keeping every other host's.
    fn record(&mut self, here: Baseline) {
        self.hosts.retain(|b| !b.is_of(&here));
        self.hosts.push(here);
        self.hosts
            .sort_by(|a, b| (&a.cpu, &a.toolchain).cmp(&(&b.cpu, &b.toolchain)));
    }
}

/// What the guard concluded.
pub enum Outcome {
    /// Every rung is within its baseline, or the baseline was recorded.
    Held,
    /// There is no instruction counter here; nothing was compared.
    Skipped(String),
    /// A rung rose above its baseline, or the measurement failed.
    Failed(String),
}

/// Measure the built-in suite with the release `polydat` binary at
/// `exe`, which the caller has built, and hold it to this host's
/// baseline at `root`'s [`BASELINE`], skipping where there is none; with
/// `update`, record it there as this host's instead.
pub fn guard(root: &Path, exe: &Path, update: bool) -> Outcome {
    if !cfg!(target_os = "linux") {
        return Outcome::Skipped(
            "the instruction counter it reads is Linux's perf_event; this is not Linux".into(),
        );
    }
    let measured = match measure(exe) {
        Ok(m) => m,
        Err(e) => return Outcome::Failed(e),
    };
    if measured.is_empty() {
        return Outcome::Skipped(
            "polydat perf counted no instructions: this system refuses the perf_event counter \
             (a container, or kernel.perf_event_paranoid above 2)"
                .into(),
        );
    }
    let path = root.join(BASELINE);
    let here = Baseline {
        toolchain: toolchain(),
        cpu: cpu(),
        rungs: measured,
    };
    let mut baselines = match Baselines::read(&path) {
        Ok(b) => b,
        Err(e) => return Outcome::Failed(e),
    };
    if update {
        for (rung, v) in &here.rungs {
            eprintln!("  {rung:<28} {v:>8.1}");
        }
        let (toolchain, cpu) = (here.toolchain.clone(), here.cpu.clone());
        baselines.record(here);
        return match baselines.write(&path) {
            Ok(()) => {
                eprintln!(
                    "recorded the baseline of {toolchain} on {cpu} in {}",
                    path.display()
                );
                Outcome::Held
            }
            Err(e) => Outcome::Failed(e),
        };
    }
    match baselines.of(&here) {
        Some(baseline) => compare(baseline, &here),
        None => Outcome::Skipped(no_baseline(&here)),
    }
}

/// Why the guard skips a host with no baseline: the counts of another
/// processor or toolchain say nothing about this one's.
fn no_baseline(here: &Baseline) -> String {
    format!(
        "there is no baseline for {} on {} in {BASELINE}, and the counts of another \
         processor or toolchain do not hold for this one; record this host's with `cargo \
         xtask perf-guard --update`",
        here.toolchain, here.cpu
    )
}

/// Hold `here` to `baseline`, its host's, printing a row per rung.
fn compare(baseline: &Baseline, here: &Baseline) -> Outcome {
    eprintln!(
        "  {:<28} {:>9} {:>9} {:>8}",
        "rung (instr/cycle)", "baseline", "now", "change"
    );
    let mut risen = Vec::new();
    let mut fallen = Vec::new();
    for (rung, &was) in &baseline.rungs {
        let Some(&now) = here.rungs.get(rung) else {
            risen.push(format!("{rung} was not measured"));
            continue;
        };
        let change = (now - was) / was * 100.0;
        eprintln!("  {rung:<28} {was:>9.1} {now:>9.1} {change:>+7.2}%");
        if change > TOLERANCE_PERCENT {
            risen.push(format!("{rung} rose {change:+.2}% ({was:.1} to {now:.1})"));
        } else if change < -TOLERANCE_PERCENT {
            fallen.push(rung.clone());
        }
    }
    for rung in here
        .rungs
        .keys()
        .filter(|r| !baseline.rungs.contains_key(*r))
    {
        eprintln!("  {rung:<28} {:>9} {:>9.1}", "-", here.rungs[rung]);
    }
    if !fallen.is_empty() {
        eprintln!(
            "note: {} fell more than {TOLERANCE_PERCENT}% below the baseline; `cargo xtask \
             perf-guard --update` records the gain so the guard holds it",
            fallen.join(", ")
        );
    }
    if risen.is_empty() {
        Outcome::Held
    } else {
        Outcome::Failed(format!(
            "instructions per cycle rose more than {TOLERANCE_PERCENT}% above the baseline of \
             {} on {}: {}. Find what the change added to the cycle path; when the rise is \
             wanted, record it with `cargo xtask perf-guard --update`.",
            baseline.toolchain,
            baseline.cpu,
            risen.join("; ")
        ))
    }
}

/// One round of the built-in suite: each rung's instructions per cycle,
/// by `group/engine`; empty when the binary counted none.
fn measure(exe: &Path) -> Result<BTreeMap<String, f64>, String> {
    let out = Command::new(exe)
        .args(PERF_ARGS)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} perf failed: {}",
            exe.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let report: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{} perf did not report a round: {e}", exe.display()))?;
    let mut rungs = BTreeMap::new();
    for r in report["results"].as_array().into_iter().flatten() {
        let (Some(group), Some(engine)) = (r["group"].as_str(), r["engine"].as_str()) else {
            continue;
        };
        let counts: Vec<f64> = r["instructions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_f64)
            .collect();
        if let Some(least) = counts.into_iter().reduce(f64::min) {
            rungs.insert(format!("{group}/{engine}"), (least * 10.0).round() / 10.0);
        }
    }
    Ok(rungs)
}

/// The toolchain the guard runs under, as `rustc --version` names it.
fn toolchain() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "an unknown toolchain".into())
}

/// The processor, as `/proc/cpuinfo` names it.
fn cpu() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|l| l.strip_prefix("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, name)| name.trim().to_string())
        })
        .unwrap_or_else(|| "an unknown processor".into())
}

/// The release `polydat` binary under `root`'s target directory.
pub fn release_binary(root: &Path) -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    target
        .join("release")
        .join(format!("polydat{}", std::env::consts::EXE_SUFFIX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline(rungs: &[(&str, f64)]) -> Baseline {
        on("t", "c", rungs)
    }

    fn on(toolchain: &str, cpu: &str, rungs: &[(&str, f64)]) -> Baseline {
        Baseline {
            toolchain: toolchain.into(),
            cpu: cpu.into(),
            rungs: rungs.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    /// A rise within the tolerance holds, one beyond it fails by the
    /// rung's name, and a fall holds.
    #[test]
    fn a_rise_beyond_the_tolerance_fails_by_name() {
        let was = baseline(&[("ladder/native", 1000.0), ("ladder/closures", 2000.0)]);
        let within = baseline(&[("ladder/native", 1001.0), ("ladder/closures", 1990.0)]);
        assert!(matches!(compare(&was, &within), Outcome::Held));
        let fell = baseline(&[("ladder/native", 900.0), ("ladder/closures", 2000.0)]);
        assert!(matches!(compare(&was, &fell), Outcome::Held));
        let rose = baseline(&[("ladder/native", 1002.0), ("ladder/closures", 2000.0)]);
        match compare(&was, &rose) {
            Outcome::Failed(why) => assert!(why.contains("ladder/native rose"), "{why}"),
            _ => panic!("a rise of 0.2% holds"),
        }
    }

    /// A rung the baseline has and the measurement lacks fails.
    #[test]
    fn a_missing_rung_fails() {
        let was = baseline(&[("ladder/native", 1000.0)]);
        let none = baseline(&[]);
        assert!(matches!(compare(&was, &none), Outcome::Failed(_)));
    }

    /// The baselines in the repository read, and hold the one taken on
    /// the Xeon 8375C with rustc 1.100.0, which names a rung of every
    /// engine on the ladder.
    #[test]
    fn the_recorded_baseline_reads() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let all = Baselines::read(&root.join(BASELINE)).unwrap();
        let xeon = on(
            "rustc 1.100.0 (0ef1bc386 2026-11-09)",
            "Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz",
            &[],
        );
        let b = all.of(&xeon).expect("the Xeon 8375C baseline");
        for engine in ["interpreter", "closures", "native", "pure-native"] {
            assert!(
                b.rungs.contains_key(&format!("ladder/{engine}")),
                "{engine}"
            );
        }
    }

    /// A host is held to its own baseline only: one of another processor
    /// or toolchain is none, and the guard skips it, naming both and how
    /// to record one.
    #[test]
    fn a_host_is_held_to_its_own_baseline() {
        let mut all = Baselines { hosts: Vec::new() };
        all.record(on("rustc 1", "cpu a", &[("ladder/native", 1000.0)]));
        all.record(on("rustc 2", "cpu a", &[("ladder/native", 900.0)]));
        let here = on("rustc 1", "cpu a", &[("ladder/native", 1000.0)]);
        assert_eq!(all.of(&here).unwrap().rungs["ladder/native"], 1000.0);
        let elsewhere = on("rustc 1", "cpu b", &[("ladder/native", 1000.0)]);
        assert!(all.of(&elsewhere).is_none());
        let why = no_baseline(&elsewhere);
        assert!(
            why.contains("rustc 1 on cpu b") && why.contains("perf-guard --update"),
            "{why}"
        );
    }

    /// Recording a host's baseline replaces that host's and keeps every
    /// other's, through the file's text.
    #[test]
    fn recording_keeps_every_other_hosts_baseline() {
        let mut all = Baselines { hosts: Vec::new() };
        all.record(on("rustc 1", "cpu b", &[("ladder/native", 1000.0)]));
        all.record(on("rustc 1", "cpu a", &[("ladder/native", 2000.0)]));
        all.record(on("rustc 1", "cpu b", &[("ladder/native", 990.0)]));
        let again = Baselines::parse(&all.text()).unwrap();
        let hosts: Vec<(&str, f64)> = again
            .hosts
            .iter()
            .map(|b| (b.cpu.as_str(), b.rungs["ladder/native"]))
            .collect();
        assert_eq!(hosts, [("cpu a", 2000.0), ("cpu b", 990.0)]);
    }
}

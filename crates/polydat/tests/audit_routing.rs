// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Where the audit channel's lines go when no sink is installed
//! (`library::support::audit`): to the `log` crate at their level, so
//! the host's logger decides what shows, and never to stderr.
//!
//! Each case runs in a process of its own, the test binary run again
//! with [`CHILD`] naming the case, since the sink and the `log` logger
//! are each installed once per process and stderr is the process's.

use std::process::Command;
use std::sync::Mutex;

use polydat::dsl::CompileOptions;
use polydat::{Engine, JitMode};

/// The variable that names the case a re-run of this binary performs.
const CHILD: &str = "POLYDAT_AUDIT_ROUTING_CHILD";

/// A program whose interpreter build fuses a native cone, which writes
/// `jit cone: fused …` to the audit channel at `Debug`.
const FUSES: &str = "id := hash(cycle + seed)\n";

fn build_cone() {
    let mut kernel = polydat::dsl::compile(
        FUSES,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .expect("compiles");
    kernel.put_coordinates(&[1, 2]);
    let _ = kernel.pull("id");
}

/// This binary run again on `test` alone, with [`CHILD`] set to `case`:
/// its stderr, after asserting it passed.
fn rerun(test: &str, case: &str) -> String {
    let out = Command::new(std::env::current_exe().expect("the test binary"))
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, case)
        .output()
        .expect("runs");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{case}: {stdout}\n{stderr}");
    // The re-run ran the one test, not none.
    assert!(
        stdout.contains("test result: ok. 1 passed"),
        "{case}: {stdout}"
    );
    stderr
}

/// A cone build with no sink and no `log` logger writes nothing to
/// stderr, where it wrote `DBG jit cone: fused 2 members …`.
#[test]
fn a_cone_build_with_no_sink_writes_nothing_to_stderr() {
    if std::env::var(CHILD).as_deref() == Ok("silent") {
        build_cone();
        return;
    }
    let stderr = rerun(
        "audit_routing::a_cone_build_with_no_sink_writes_nothing_to_stderr",
        "silent",
    );
    assert_eq!(stderr, "", "nothing on stderr");
}

/// The records a [`Capture`] logger has taken: level, target, message.
static RECORDS: Mutex<Vec<(log::Level, String, String)>> = Mutex::new(Vec::new());

/// A `log` logger that keeps every record.
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        RECORDS.lock().unwrap().push((
            record.level(),
            record.target().to_string(),
            record.args().to_string(),
        ));
    }
    fn flush(&self) {}
}

/// With no sink, the channel's lines reach the host's `log` logger at
/// their own level: a cone build's line at `Debug`, a host's `warn` at
/// `Warn`, each targeted at the audit module, and nothing goes to
/// stderr.
#[test]
fn with_no_sink_the_lines_reach_the_log_logger() {
    if std::env::var(CHILD).as_deref() == Ok("logger") {
        static CAPTURE: Capture = Capture;
        log::set_logger(&CAPTURE).expect("the only logger");
        log::set_max_level(log::LevelFilter::Trace);
        polydat::audit::warn("a host's warning");
        build_cone();
        let records = RECORDS.lock().unwrap().clone();
        let target = "polydat_core::library::support::audit";
        assert!(
            records.contains(&(log::Level::Warn, target.into(), "a host's warning".into())),
            "{records:?}"
        );
        if cfg!(feature = "jit") {
            assert!(
                records
                    .iter()
                    .any(|(level, t, msg)| *level == log::Level::Debug
                        && t == target
                        && msg.starts_with("jit cone: fused 2 members")),
                "{records:?}"
            );
        }
        return;
    }
    let stderr = rerun(
        "audit_routing::with_no_sink_the_lines_reach_the_log_logger",
        "logger",
    );
    assert_eq!(stderr, "", "nothing on stderr");
}

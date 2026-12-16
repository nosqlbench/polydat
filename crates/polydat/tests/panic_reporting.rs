// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What polydat itself prints and logs for a node's failure, with and
//! without `set_panic_reporting_downstream`. With it on, the host
//! receives the cause once, whole, in the panic or the error it
//! receives, and polydat writes nothing to stderr and no audit record
//! above `Debug` for it; with it off, the process's panic hook prints
//! the enriched failure, as it always has.
//!
//! Each case runs in a process of its own, the test binary run again
//! with [`CHILD`] naming the case, since the flag, the panic hook and
//! the audit sink are each the process's, and so is stderr.

use std::process::Command;
use std::sync::Mutex;

use polydat::audit::LogLevel;
use polydat::dsl::compile::{CompileOptions, EmbeddingError, eval_const_expr};
use polydat::{Engine, JitMode, Provenance};

/// The variable that names the case a re-run of this binary performs.
const CHILD: &str = "POLYDAT_PANIC_REPORTING_CHILD";

/// The reason `to_i64` gives for the value `u64::MAX`.
const TO_I64: &str = "to_i64: value 18446744073709551615 exceeds i64::MAX (9223372036854775807)";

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

/// Every engine, in every provenance mode it builds.
fn engines() -> Vec<Engine> {
    let mut all = vec![Engine::Interpreter(JitMode::Off)];
    for m in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(m));
        #[cfg(feature = "jit")]
        if m != Provenance::Push {
            all.push(Engine::Native(m));
            all.push(Engine::PureNative(m));
        }
    }
    all
}

/// The records the audit sink has taken.
static RECORDS: Mutex<Vec<(LogLevel, String)>> = Mutex::new(Vec::new());

/// Report failures downstream, take the audit channel's records, and
/// fail a build-time value and a pull on every engine: the host gets
/// each cause whole, and the audit channel has nothing above `Debug`.
fn fail_downstream() {
    polydat::set_panic_reporting_downstream(true);
    polydat::audit::set_log_fn(|level, msg| RECORDS.lock().unwrap().push((level, msg.into())));

    let err = eval_const_expr("to_i64(18446744073709551615)").unwrap_err();
    let EmbeddingError::BuildValue { message, .. } = &err else {
        panic!("expected BuildValue, got {err:?}");
    };
    assert_eq!(
        message,
        &format!(
            "{TO_I64}\n  ↳ in 'out' (to_i64) while evaluating (polydat)\n  ↳ inputs: \
             [[0]=u64 18446744073709551615]"
        )
    );

    let src = "input cycle: u64\nv := to_i64(cycle)\n";
    for engine in engines() {
        let Ok(mut kernel) = polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        else {
            continue;
        };
        kernel.put_coordinates(&[u64::MAX]);
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = kernel.pull("v");
        }))
        .expect_err("the pull fails");
        let text = payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "<non-string payload>".into());
        assert!(text.starts_with(TO_I64), "{engine}: {text}");
        assert!(text.contains("\n  ↳ in 'v' (to_i64)"), "{engine}: {text}");
        assert!(
            text.contains("[0]=u64 18446744073709551615"),
            "{engine}: {text}"
        );
    }

    #[cfg(feature = "vectordata")]
    {
        let err = eval_const_expr("dataset_group_open('nope')").unwrap_err();
        assert!(
            matches!(&err, EmbeddingError::BuildValue { message, .. }
                if message.starts_with("dataset_group_open: failed to resolve 'nope': ")),
            "{err:?}"
        );
        let records = RECORDS.lock().unwrap().clone();
        assert!(
            records.iter().any(|(level, msg)| *level == LogLevel::Debug
                && msg.starts_with("dataset_group_open: failed to resolve 'nope': ")),
            "the failed resolve is in the audit trail at Debug: {records:?}"
        );
    }

    let records = RECORDS.lock().unwrap().clone();
    assert!(
        records
            .iter()
            .all(|(level, _)| matches!(level, LogLevel::Debug | LogLevel::Trace)),
        "no record above Debug: {records:?}"
    );
}

/// With reporting downstream, a node's failure reaches stderr not at
/// all: no hook print of the re-raise, no "op eval panic" notice, no
/// audit line. The host has the cause once, in what it receives.
#[test]
fn a_failure_reported_downstream_prints_nothing() {
    if std::env::var(CHILD).as_deref() == Ok("downstream") {
        fail_downstream();
        return;
    }
    let stderr = rerun(
        "panic_reporting::a_failure_reported_downstream_prints_nothing",
        "downstream",
    );
    assert_eq!(stderr, "", "nothing on stderr");
}

/// Without it, the process's panic hook prints the enriched failure, as
/// it always has, so the case above is quiet because of the flag.
#[test]
fn a_failure_reported_by_polydat_prints_the_enriched_failure() {
    if std::env::var(CHILD).as_deref() == Ok("bare") {
        let err = eval_const_expr("to_i64(18446744073709551615)").unwrap_err();
        assert!(matches!(err, EmbeddingError::BuildValue { .. }), "{err:?}");
        return;
    }
    let stderr = rerun(
        "panic_reporting::a_failure_reported_by_polydat_prints_the_enriched_failure",
        "bare",
    );
    assert!(stderr.contains(TO_I64), "{stderr}");
    assert!(stderr.contains("↳ in 'out' (to_i64)"), "{stderr}");
}

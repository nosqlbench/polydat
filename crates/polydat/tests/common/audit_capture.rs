// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The audit channel's lines, kept on the thread that logs each one, for
//! the tests of the suite that read the channel.
//!
//! The audit sink (`library::support::audit::set_log_fn`) is the
//! process's and is installed once: a second install is a no-op. The
//! suite is one binary, and `cargo test` runs its tests as threads of
//! one process, so two tests that each installed a sink of their own
//! shared whichever was installed first, and the other test's lines
//! never reached it. Every test that reads the channel reads it through
//! this one sink instead, which keeps each line on the thread that logs
//! it, so a test reads its own lines and no other test's, run alone, in
//! a process of its own (nextest) or beside the others.

use std::cell::RefCell;

use polydat::library::support::audit;

thread_local! {
    /// The lines logged on this thread since the last [`take_lines`].
    static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// The line [`install`] logs to see that the sink it installed is the
/// one the channel reaches.
const PROBE: &str = "audit_capture: the sink is installed";

/// Install the capturing sink, once for the process. Panics if another
/// sink was installed first, since no line would then reach this one.
fn install() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        audit::set_log_fn(|_, msg| LINES.with(|l| l.borrow_mut().push(msg.to_string())));
        audit::debug(PROBE);
        let lines = LINES.with(|l| std::mem::take(&mut *l.borrow_mut()));
        assert_eq!(
            lines,
            [PROBE],
            "another audit sink was installed before the suite's capturing one"
        );
    });
}

/// The audit lines logged on this thread since the last call, in the
/// order they were logged. The first call installs the sink, so a test
/// calls it once before what it measures, to drop whatever its thread
/// logged before.
pub fn take_lines() -> Vec<String> {
    install();
    LINES.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

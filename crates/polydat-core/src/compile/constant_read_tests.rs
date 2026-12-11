// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A read of a compile-constant output runs nothing, on every compiled
//! engine, whatever the constant's type and whatever node made it.
//!
//! The build folds a constant and seeds its slots, and no run runs it
//! again (engines.md §3.1). So the plan a read of a constant output
//! follows holds no step, and no failure guard: a constant `to_i64(1)`,
//! whose node calls a helper in native code and runs a Rust body on the
//! closure tier, is read as a constant `1` is. Through the baseline of
//! 0.15.0 a constant step stayed in its output's cone, so a read of the
//! output tested it, and ran under the catch where the step could fail:
//! 13 to 129 instructions per cycle a `u64` constant did not pay.

use crate::Engine;
use crate::Provenance;
use crate::ast::Value;
use crate::kernel::{Kernel, SEAL};

/// Every compiled engine in every provenance mode it has.
fn compiled_engines() -> Vec<Engine> {
    let mut all = Vec::new();
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(mode));
        if mode != Provenance::Push && cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// The constants of the tests, by output: each type a constant may
/// have, made by a node that can fail where the type is not `u64`.
const SOURCE: &str = "input cycle: u64\n\
                      u := 1\n\
                      i := to_i64(1)\n\
                      f := to_f64(3)\n\
                      s := \"text\"\n\
                      live := u64_add(cycle, u)\n";

#[test]
fn a_constant_output_s_read_runs_no_step_on_every_engine() {
    for engine in compiled_engines() {
        let mut k: Box<dyn Kernel> = crate::dsl::compile::compile(
            SOURCE,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for name in ["u", "i", "f", "s"] {
            let output = k.output(name).expect("declared");
            let plan = k.plan_read(SEAL, &[output]);
            assert!(
                plan.steps.is_empty(),
                "{engine}: a read of `{name}` runs {:?}",
                plan.steps
            );
            assert!(
                !plan.fallible && !plan.fallible_with_none,
                "{engine}: a read of `{name}` runs under the failure guard"
            );
            #[cfg(feature = "jit")]
            assert!(
                plan.units.is_empty(),
                "{engine}: a read of `{name}` runs units {:?}",
                plan.units
            );
        }
        // The output a constant feeds still runs its own step, and
        // reads the constant's seeded value.
        let live = k.output("live").expect("declared");
        let plan = k.plan_read(SEAL, &[live]);
        assert!(
            !plan.steps.is_empty() || {
                #[cfg(feature = "jit")]
                {
                    !plan.units.is_empty()
                }
                #[cfg(not(feature = "jit"))]
                {
                    false
                }
            },
            "{engine}: a read of `live` runs nothing"
        );
        for cycle in 0..3u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("u"), Value::U64(1), "{engine}");
            assert_eq!(k.pull("i"), Value::I64(1), "{engine}");
            assert_eq!(k.pull("f"), Value::F64(3.0), "{engine}");
            assert_eq!(k.pull("s").as_str(), "text", "{engine}");
            assert_eq!(k.pull("live"), Value::U64(cycle + 1), "{engine}");
        }
    }
}

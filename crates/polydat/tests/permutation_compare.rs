// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The `examples/permutation_compare.polydat` workload, on every engine
//! in every provenance mode it builds: its throughput outputs are
//! permutations of the length a host sets before initialization, and
//! its statistics, which pass each permutation to one module as a
//! function, land near a random permutation's for `cycle_walk` and far
//! from it on the LFSR's jump.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::Kernel;
use polydat::{Engine, JitMode, Provenance};

const PROGRAM: &str = include_str!("../examples/permutation_compare.polydat");

/// The length the tests set, and the window: every position but the
/// last, so each measure reads the whole permutation.
const LENGTH: u64 = 1024;
const WINDOW: u64 = LENGTH - 1;

/// Every engine in every provenance mode it builds, pure native
/// included where the build has it.
fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(
        [
            Provenance::Raw,
            Provenance::Push,
            Provenance::Pull,
            Provenance::PushPull,
        ]
        .iter()
        .map(|&p| Engine::Closures(p)),
    );
    if cfg!(feature = "jit") {
        // Native has no push-only kernel (engines.md §4).
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

/// The example on `engine`, with `length` and `window` set before the
/// kernel is initialized.
fn kernel(engine: Engine) -> Box<dyn Kernel> {
    let options = CompileOptions::default().engine(engine);
    let program = compile(PROGRAM, &options)
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
        .into_program();
    let mut kernel = program.create_uninitialized();
    kernel
        .set_input("length", Value::U64(LENGTH))
        .expect("length is an extern");
    kernel
        .set_input("window", Value::U64(WINDOW))
        .expect("window is an extern");
    kernel.init().expect("initializes");
    kernel
}

/// `output` as an `f64`.
fn f64_of(kernel: &mut dyn Kernel, output: &str) -> f64 {
    match kernel.pull(output) {
        Value::F64(x) => x,
        other => panic!("{output} is {other:?}"),
    }
}

/// The performance guide's quote of the example's statistics calls, and
/// the sweep its header and the guide both show, are the file's.
#[test]
fn the_performance_guide_quotes_the_example() {
    let guide = include_str!("../docs/guides/performance.md");
    let section = guide
        .split("\n## A workload: two permutations\n")
        .nth(1)
        .expect("the guide has the section")
        .split("\n## ")
        .next()
        .unwrap();
    let mut blocks = section.split("```").skip(1).step_by(2);
    let sweep = blocks.next().expect("the sweep").trim_start_matches("sh\n");
    for line in sweep.lines() {
        assert!(
            PROGRAM.contains(&format!("//   {line}\n")),
            "the header lacks the guide's sweep line {line:?}"
        );
    }
    let calls = blocks
        .next()
        .expect("the calls")
        .trim_start_matches("text\n");
    for line in calls.lines() {
        assert!(
            PROGRAM.lines().any(|l| l == line),
            "the example lacks the guide's line {line:?}"
        );
    }
}

/// Each throughput output visits every position of `[0, length)` once
/// over `length` cycles.
#[test]
fn the_throughput_outputs_are_permutations_of_the_length() {
    for engine in every_engine() {
        let mut k = kernel(engine);
        for output in ["lfsr", "feistel"] {
            let mut seen: Vec<u64> = (0..LENGTH)
                .map(|c| {
                    k.put_coordinates(&[c]);
                    k.pull(output).as_u64()
                })
                .collect();
            seen.sort_unstable();
            assert_eq!(
                seen,
                (0..LENGTH).collect::<Vec<_>>(),
                "{engine}: {output} is a permutation"
            );
        }
    }
}

/// The measures of a random permutation, the example's `random`, with
/// the standard deviation of each over `WINDOW` independent uniform
/// positions: the jump and the displacement are each the distance
/// between two uniform points (density `2(1 − x)`: mean 1/3, variance
/// 1/18, so 0.2357/√w), the ascent a fair coin (0.5/√w), the
/// correlation term a product of two scaled uniforms of variance 1/12
/// each, times 12 (1/√w), and the jump variance the sample variance of
/// the distance, whose fourth central moment is 1/135 (so
/// √(1/135 − 1/324)/√w = 0.0657/√w).
const MEASURES: [(&str, f64, f64); 5] = [
    ("jump", 1.0 / 3.0, 0.2357),
    ("ascent", 0.5, 0.5),
    ("displacement", 1.0 / 3.0, 0.2357),
    ("correlation", 0.0, 1.0),
    ("jump_variance", 1.0 / 18.0, 0.0657),
];

/// `cycle_walk` lands within five standard deviations of a random
/// permutation on every measure. The order is fixed by the seed, so
/// this is a deterministic check of one order, and five deviations is
/// wide enough that it is not one draw's luck while still far
/// narrower than the LFSR's miss below. The LFSR's mean jump is a
/// half, where a random order's is a third: more than ten deviations
/// off. The example's `random` record holds the ideals, and every
/// engine answers the same.
#[test]
fn the_statistics_land_near_their_ideals_for_cycle_walk_and_not_for_shuffle() {
    let root_w = (WINDOW as f64).sqrt();
    let mut first: Option<Vec<f64>> = None;
    for engine in every_engine() {
        let mut k = kernel(engine);
        k.put_coordinates(&[0]);
        let mut all = Vec::new();
        for (member, ideal, deviation) in MEASURES {
            assert_eq!(
                f64_of(k.as_mut(), &format!("random.{member}")),
                ideal,
                "{engine}: random.{member}"
            );
            let got = f64_of(k.as_mut(), &format!("feistel_stats.{member}"));
            let tolerance = 5.0 * deviation / root_w;
            assert!(
                (got - ideal).abs() <= tolerance,
                "{engine}: feistel_stats.{member} is {got}, beyond {tolerance} of {ideal}"
            );
            all.push(got);
            all.push(f64_of(k.as_mut(), &format!("lfsr_stats.{member}")));
        }
        let lfsr_jump = f64_of(k.as_mut(), "lfsr_stats.jump");
        assert!(
            (lfsr_jump - 1.0 / 3.0).abs() > 10.0 * 0.2357 / root_w,
            "{engine}: lfsr_stats.jump is {lfsr_jump}, near a random order's"
        );
        match &first {
            None => first = Some(all),
            Some(want) => assert_eq!(&all, want, "{engine}: the same statistics"),
        }
    }
}

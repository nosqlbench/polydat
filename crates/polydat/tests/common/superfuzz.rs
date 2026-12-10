// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The budget and combination order every superfuzz shares.
//!
//! A superfuzz names its combinatoric dimensions (each a count of the
//! values it can take) and a check to run on one combination. [`run`]
//! walks the full product of the dimensions in a stratified order and
//! stops at whichever comes first of `SUPERFUZZ_MAX_COMBINATIONS`
//! combinations (default 1000) and `SUPERFUZZ_MAX_SECONDS` seconds of
//! wall time (default 60). A value of 0, or no value, takes the
//! default; a large number such as `18446744073709551615` lifts the
//! limit. The time is checked between combinations, so a run ends
//! within one combination of the limit.
//!
//! The order is a bijection of the product in which every dimension
//! changes on every step. The dimensions are ranked by size, largest
//! first, and combination `i` is written in mixed radix with the
//! largest dimension as the fastest digit `e0`. Dimension `m` then
//! takes the value `(e_m + u_m·e_0 + d_m(e_1, …, e_(m-1))) mod n_m`:
//! its own digit, shifted by the fastest digit times a unit `u_m`
//! modulo `n_m`, and by a number drawn from the digits between. The
//! first `n_0` combinations therefore take every value of every
//! dimension, depths included, and so does each later round of `n_0`,
//! so a budget cut never leaves a dimension or a depth unvisited once
//! the budget reaches the size of the largest dimension.
//!
//! The drawn shift is what makes the rounds differ. A shift that only
//! summed the faster digits would make every slower dimension a
//! function of that one sum for as long as its own digit stood at 0,
//! which is longer than any budget: two dimensions of one size would
//! take equal values, and two of different sizes only the few pairs
//! the sum allows. Drawn per dimension, the shifts are unrelated, so
//! from the second round on the smaller dimensions meet in every
//! pairing a budget has room for. `u_m` is 1 for the first dimension
//! of each size and the next unit for each later one, so that two of a
//! size differ in the first round too, where the size has more than
//! one unit.
//!
//! A check given to [`run_effective`] says, beside its violations,
//! whether the combination was effective: whether its program went
//! down the path its dimension values aim at (it compiled and ran) and
//! did not end at an error the invariants only require to be a
//! sentence. A value that is reached and never effective is fuzzing
//! nothing. [`run`] takes a check that reports violations only, and
//! neither reports nor requires effectiveness.
//!
//! At the end the run prints the combinations it covered of the total,
//! the values of each dimension it reached and the ones it reached
//! effectively, the count of combinations each named check was made
//! on, why it stopped, and the violations it found, the first 30,000
//! characters of them; `SUPERFUZZ_REPORT` names a file to write them
//! all to, or a directory to write them to as `<name>.txt`. It fails
//! on any violation, and, when the combination limit allows a full
//! first round (it is at least the size of the largest dimension), on
//! any dimension value the run did not reach or reached without ever
//! being effective.

use std::time::{Duration, Instant};

/// The default count of combinations a superfuzz covers.
pub const DEFAULT_MAX_COMBINATIONS: u64 = 1000;
/// The default wall time of a superfuzz, in seconds.
pub const DEFAULT_MAX_SECONDS: u64 = 60;

/// A numeric environment variable, or `default` when it is unset,
/// unparsable, or 0.
pub fn env_nonzero(name: &str, default: u64) -> u64 {
    match std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
    {
        Some(0) | None => default,
        Some(v) => v,
    }
}

/// Seeds run per combination: `SUPERFUZZ_SEEDS`, default 1.
pub fn seeds_per_combination() -> u64 {
    env_nonzero("SUPERFUZZ_SEEDS", 1)
}

/// The seed of the `k`th run of combination `index`, decorrelated
/// from `base` by a splitmix64 finalizer so neighbouring combinations
/// draw unrelated tails.
pub fn seed_for(base: u64, index: u64, k: u64) -> u64 {
    let mut z = base
        .wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(k.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The count and time limits of one run.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub max_combinations: u64,
    pub max_time: Duration,
}

impl Budget {
    /// `SUPERFUZZ_MAX_COMBINATIONS` and `SUPERFUZZ_MAX_SECONDS`, each
    /// defaulted when unset or 0.
    pub fn from_env() -> Self {
        Budget {
            max_combinations: env_nonzero("SUPERFUZZ_MAX_COMBINATIONS", DEFAULT_MAX_COMBINATIONS),
            max_time: Duration::from_secs(env_nonzero(
                "SUPERFUZZ_MAX_SECONDS",
                DEFAULT_MAX_SECONDS,
            )),
        }
    }
}

/// The stratified order over the product of dimension sizes.
pub struct Stratified {
    sizes: Vec<usize>,
    /// Dimension indices, largest size first.
    rank: Vec<usize>,
    /// For the dimension at each rank position, how many faster
    /// dimensions have its size.
    twins: Vec<u64>,
    total: u64,
}

/// The `k`th unit modulo `n`, counting from 1 and wrapping: an integer
/// coprime to `n`, so that its multiples take every residue.
fn unit(n: u64, k: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let units: Vec<u64> = (1..n.max(2)).filter(|&u| gcd(u, n) == 1).collect();
    units[(k % units.len() as u64) as usize]
}

impl Stratified {
    pub fn new(sizes: &[usize]) -> Self {
        assert!(
            sizes.iter().all(|&n| n > 0),
            "a superfuzz dimension has no values: {sizes:?}"
        );
        let mut rank: Vec<usize> = (0..sizes.len()).collect();
        rank.sort_by_key(|&d| std::cmp::Reverse(sizes[d]));
        let total = sizes
            .iter()
            .try_fold(1u64, |acc, &n| acc.checked_mul(n as u64))
            .unwrap_or(u64::MAX);
        let twins = rank
            .iter()
            .enumerate()
            .map(|(position, &d)| {
                rank[..position]
                    .iter()
                    .filter(|&&e| sizes[e] == sizes[d])
                    .count() as u64
            })
            .collect();
        Stratified {
            sizes: sizes.to_vec(),
            rank,
            twins,
            total,
        }
    }

    /// The size of the full product, saturated at `u64::MAX`.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// The value of each dimension, in declaration order, of the
    /// `index`th combination.
    pub fn digits(&self, index: u64) -> Vec<usize> {
        let mut out = vec![0; self.sizes.len()];
        let mut rest = index;
        let mut digits: Vec<u64> = Vec::with_capacity(self.rank.len());
        for (&d, &twins) in self.rank.iter().zip(&self.twins) {
            let n = self.sizes[d] as u64;
            let e = rest % n;
            rest /= n;
            let shift = match digits.as_slice() {
                [] => 0,
                [first, between @ ..] => {
                    // Drawn from the dimension and the digits between,
                    // and 0 while they all stand at 0.
                    let drawn = if between.iter().all(|&digit| digit == 0) {
                        0
                    } else {
                        between
                            .iter()
                            .fold(d as u64 + 1, |acc, &digit| seed_for(acc, digit, d as u64))
                    };
                    (unit(n, twins) * (first % n) + drawn % n) % n
                }
            };
            out[d] = ((e + shift) % n) as usize;
            digits.push(e);
        }
        out
    }
}

/// Why a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Exhausted,
    Count,
    Time,
}

/// What one combination's check found.
#[derive(Debug, Default)]
pub struct Outcome {
    /// The invariant violations, one message each.
    pub violations: Vec<String>,
    /// Whether the combination's program compiled and ran, so that its
    /// dimension values were exercised and not only refused.
    pub effective: bool,
    /// The dimensions, by index, whose value an effective combination
    /// still did not exercise: the program ran and held no construct
    /// the value applies to.
    pub idle: Vec<usize>,
    /// The checks the combination's program was put through beyond the
    /// ones every program gets, by name. The run reports how many
    /// combinations each was made on.
    pub checks: Vec<&'static str>,
}

/// [`run_effective`] for a check every combination of which is
/// effective: one that has no error path of its own to end at.
pub fn run(
    name: &str,
    dims: &[(&str, usize)],
    mut check: impl FnMut(&[usize], u64) -> Vec<String>,
) {
    walk(name, dims, false, |values, index| Outcome {
        violations: check(values, index),
        effective: true,
        idle: Vec::new(),
        checks: Vec::new(),
    });
}

/// Walk the product of `dims` (name, size) in the stratified order,
/// calling `check(values, index)` on each combination until the
/// budget runs out, then print the coverage and fail on any violation,
/// and on a dimension value left unreached or never effective by a
/// budget whose combination limit allows a full first round.
pub fn run_effective(
    name: &str,
    dims: &[(&str, usize)],
    check: impl FnMut(&[usize], u64) -> Outcome,
) {
    walk(name, dims, true, check);
}

/// The walk behind [`run`] and [`run_effective`]. `tracked` says
/// whether the check reports effectiveness, and so whether the run
/// reports it and fails on a value that never was effective.
fn walk(
    name: &str,
    dims: &[(&str, usize)],
    tracked: bool,
    mut check: impl FnMut(&[usize], u64) -> Outcome,
) {
    let budget = Budget::from_env();
    let sizes: Vec<usize> = dims.iter().map(|d| d.1).collect();
    let order = Stratified::new(&sizes);
    let total = order.total();
    let mut reached: Vec<Vec<bool>> = sizes.iter().map(|&n| vec![false; n]).collect();
    let mut effective: Vec<Vec<bool>> = reached.clone();
    let mut effective_count = 0u64;
    let mut checks: std::collections::BTreeMap<&'static str, u64> = Default::default();
    let mut violations: Vec<String> = Vec::new();
    let start = Instant::now();
    let mut covered = 0u64;
    let stop = loop {
        if covered >= total {
            break Stop::Exhausted;
        }
        if covered >= budget.max_combinations {
            break Stop::Count;
        }
        if start.elapsed() >= budget.max_time {
            break Stop::Time;
        }
        let values = order.digits(covered);
        for (d, &v) in values.iter().enumerate() {
            reached[d][v] = true;
        }
        let outcome = check(&values, covered);
        if outcome.effective {
            effective_count += 1;
            for (d, &v) in values.iter().enumerate() {
                if !outcome.idle.contains(&d) {
                    effective[d][v] = true;
                }
            }
        }
        for name in &outcome.checks {
            *checks.entry(name).or_default() += 1;
        }
        let found = outcome.violations;
        if !found.is_empty() {
            let named: Vec<String> = dims
                .iter()
                .zip(&values)
                .map(|((n, _), v)| format!("{n}={v}"))
                .collect();
            let tag = format!("[combination {covered}: {}]", named.join(" "));
            violations.extend(found.into_iter().map(|f| format!("{tag} {f}")));
        }
        covered += 1;
        if covered.is_multiple_of(250) {
            eprintln!(
                "{name}: {covered} combinations in {:.1}s, {} violation(s) so far",
                start.elapsed().as_secs_f64(),
                violations.len()
            );
        }
    };
    let elapsed = start.elapsed().as_secs_f64();
    let why = match stop {
        Stop::Exhausted => "every combination was covered".to_string(),
        Stop::Count => format!(
            "the combination limit of {} was reached (SUPERFUZZ_MAX_COMBINATIONS)",
            budget.max_combinations
        ),
        Stop::Time => format!(
            "the time limit of {}s was reached (SUPERFUZZ_MAX_SECONDS)",
            budget.max_time.as_secs()
        ),
    };
    let per_dim = |hit: &[Vec<bool>]| -> String {
        dims.iter()
            .zip(hit)
            .map(|((n, size), r)| format!("{n} {}/{size}", r.iter().filter(|b| **b).count()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    // The values of each dimension `hit` lacks, as `name=value`.
    let missing = |hit: &[Vec<bool>]| -> Vec<String> {
        dims.iter()
            .zip(hit)
            .flat_map(|((n, _), r)| {
                r.iter()
                    .enumerate()
                    .filter(|(_, b)| !**b)
                    .map(move |(v, _)| format!("{n}={v}"))
            })
            .collect()
    };
    // A combination limit below the largest dimension cannot complete
    // the first round, so such a run is a sample and is only reported.
    let widest = sizes.iter().copied().max().unwrap_or(0) as u64;
    if budget.max_combinations >= widest {
        let unreached = missing(&reached);
        if !unreached.is_empty() {
            violations.push(format!(
                "the budget reached {covered} combinations and left these dimension values \
                 unreached: {}",
                unreached.join(", ")
            ));
        }
        let idle: Vec<String> = missing(&effective)
            .into_iter()
            .filter(|v| !unreached.contains(v))
            .collect();
        if tracked && !idle.is_empty() {
            violations.push(format!(
                "these dimension values were reached and never effective, so no program \
                 holding one compiled and ran: {}",
                idle.join(", ")
            ));
        }
    }
    let effect = if tracked {
        format!(
            "\n{name}: dimension values effective: {}\n{name}: {effective_count} of {covered} \
             combinations were effective",
            per_dim(&effective)
        )
    } else {
        String::new()
    };
    eprintln!(
        "{name}: covered {covered} of {total} combinations in {elapsed:.1}s; stopped because \
         {why}.\n{name}: dimension values reached: {}{effect}{}\n{name}: {} violation(s)",
        per_dim(&reached),
        checks
            .iter()
            .map(|(what, n)| format!("\n{name}: {what}: {n} combination(s)"))
            .collect::<String>(),
        violations.len()
    );
    let mut report = violations.join("\n---\n");
    // The failure message is cut to a readable length; the whole report
    // goes to the file `SUPERFUZZ_REPORT` names, or to `<name>.txt` in
    // the directory it names.
    if let Some(path) = std::env::var_os("SUPERFUZZ_REPORT") {
        let mut path = std::path::PathBuf::from(path);
        if path.is_dir() {
            path.push(format!("{name}.txt"));
        }
        if let Err(e) = std::fs::write(&path, &report) {
            eprintln!("{name}: the report was not written to {path:?}: {e}");
        }
    }
    const MAX_REPORT: usize = 30_000;
    if report.len() > MAX_REPORT {
        let mut cut = MAX_REPORT;
        while !report.is_char_boundary(cut) {
            cut -= 1;
        }
        report.truncate(cut);
        report.push_str("\n… (report truncated)");
    }
    assert!(
        violations.is_empty(),
        "{name}: invariants violated ({} failures over {covered} of {total} \
         combinations):\n\n{report}",
        violations.len()
    );
}

#[test]
fn stratified_order_is_a_bijection_that_visits_every_value_first() {
    let sizes = [3usize, 5, 2, 4];
    let order = Stratified::new(&sizes);
    assert_eq!(order.total(), 120);
    let mut seen = std::collections::HashSet::new();
    for i in 0..order.total() {
        assert!(seen.insert(order.digits(i)), "combination {i} repeats");
    }
    // The first round, as long as the largest dimension, reaches every
    // value of every dimension.
    for (d, &n) in sizes.iter().enumerate() {
        let hit: std::collections::HashSet<usize> = (0..5).map(|i| order.digits(i)[d]).collect();
        assert_eq!(hit.len(), n, "dimension {d} not covered in the first round");
    }
}

#[test]
fn the_smaller_dimensions_take_every_pair_of_values_early() {
    // Four dimensions of size 5 and three of size 2 under two larger
    // ones: within the product of the two largest, every pair of
    // values of two of the smaller dimensions occurs, whatever their
    // sizes, and every round covers every value.
    let sizes = [5usize, 2, 38, 5, 2, 36, 5, 5, 2];
    let order = Stratified::new(&sizes);
    let mut seen = std::collections::HashSet::new();
    let window = 38 * 36;
    let rows: Vec<Vec<usize>> = (0..window).map(|i| order.digits(i)).collect();
    for row in &rows {
        assert!(seen.insert(row.clone()), "a combination repeats");
    }
    for round in rows.chunks(38) {
        for (d, &n) in sizes.iter().enumerate() {
            let hit: std::collections::HashSet<usize> = round.iter().map(|r| r[d]).collect();
            assert_eq!(hit.len(), n, "dimension {d} not covered in a round");
        }
    }
    for a in 0..sizes.len() {
        for b in a + 1..sizes.len() {
            if sizes[a] > 5 || sizes[b] > 5 {
                continue;
            }
            let pairs: std::collections::HashSet<(usize, usize)> =
                rows.iter().map(|r| (r[a], r[b])).collect();
            assert_eq!(
                pairs.len(),
                sizes[a] * sizes[b],
                "dimensions {a} and {b}, of sizes {} and {}, move together",
                sizes[a],
                sizes[b]
            );
        }
    }
}

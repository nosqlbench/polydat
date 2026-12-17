// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The combination selection, tiers and coverage gate every superfuzz
//! shares.
//!
//! A superfuzz names its combinatoric dimensions in a [`Space`] (each a
//! name and the names of its values), says which pairs (or triples) of
//! values no program can exercise together ([`Space::exclude`]), which
//! pairs no combination may hold because its program never runs
//! ([`Space::forbid`]), which dimensions interact closely enough to be
//! covered three at a time ([`Space::interacting`]), and how to tell,
//! from a combination's generated program alone, which dimensions it
//! leaves idle ([`Space::predict`]). [`cover`] then selects the
//! combinations by design rather than by chance and runs a check on
//! each, on as many threads as the machine has. [`run`] and
//! [`run_effective`] take a bare list of dimensions, with no rules, and
//! a check written against values and a key, run one at a time.
//!
//! # The covering set
//!
//! The default tier, *covering*, runs one deterministic set:
//!
//! 1. **Pairs.** A covering array built greedily ([`Design`]): every
//!    value of every dimension, and every pair of values of any two
//!    dimensions the space does not exclude, appears in a combination
//!    whose program exercises both values. Each combination starts from
//!    a pair not yet covered; the other dimensions are filled one at a
//!    time, in an order drawn per candidate, each with the value that
//!    covers most of the pairs still uncovered against the values
//!    already placed. Of three such candidates the one covering most
//!    pairs that its program actually exercises is kept (the space's
//!    predictor says which dimensions are idle in it); when none
//!    exercises its starting pair, up to 48 random completions are
//!    tried. A pair no candidate exercises is reported by name, as is
//!    a value every pair of which is excluded.
//! 2. **Triples.** For each group of dimensions the fuzzer marks as
//!    interacting, every triple of values of three of the group's
//!    dimensions, with no pair of it excluded, is covered the same way.
//! 3. **Neighbours.** For each combination that is the only one
//!    covering some pair or triple, combinations that differ from it in
//!    exactly one dimension by one step forward through that
//!    dimension's values (the next value the space admits, wrapping at
//!    the end), in `k` dimensions taken in turn: the `i`th such
//!    combination steps dimension `i`, then `i + 1`, modulo the count of
//!    dimensions, so the steps spread over every dimension. `k` is 1
//!    unless the space ([`Space::neighbours`]) or `SUPERFUZZ_NEIGHBOURS`
//!    (a count, or `all` for every dimension) says otherwise, so the
//!    neighbours number at most `k` times the pairwise and three-way
//!    set, fewer after those already in the set are dropped; the run
//!    prints how many it added.
//! 4. **Repair.** A pair, triple or value the set covered only in
//!    combinations that did not run, or ran with one of its dimensions
//!    idle, is covered again, with a fresh seed, for up to eight rounds:
//!    first grafted onto an effective combination that already holds
//!    most of its values (one not yet run), and failing that built as
//!    in (1) of values whose pairs with the others some effective
//!    combination already held. What is still not covered after that
//!    is reported by name and fails the run: a pair no program can run
//!    with is for the space's rules to exclude or forbid, with a reason.
//!
//! The coverage gate therefore holds by construction: every value, pair
//! and triple the rules leave is a target the design exercises, and a
//! run fails, naming each, on one it could not make effective.
//!
//! # Tiers and environment
//!
//! - `SUPERFUZZ_MODE=covering` (the default): the covering set, with no
//!   time budget.
//! - `SUPERFUZZ_MODE=deep`, also chosen whenever
//!   `SUPERFUZZ_MAX_COMBINATIONS` or `SUPERFUZZ_MAX_SECONDS` is set: the
//!   covering set, then combinations drawn at random from
//!   `SUPERFUZZ_DEEP_SEED` (printed; drawn from the clock when unset)
//!   until `SUPERFUZZ_MAX_COMBINATIONS` random combinations have run
//!   (default 1000) or `SUPERFUZZ_MAX_SECONDS` have passed since the
//!   start (default 600). 0 or no value takes the default; a large
//!   number lifts the limit. The covering set is never cut short.
//! - `SUPERFUZZ_FOCUS=<dimension>=<value>[,…]`: restrict the named
//!   dimensions to the named values (by index, by the value's name, or
//!   by a part of its name that only one value holds) and run the
//!   covering set of what remains: each focused value against every
//!   pair, triple and neighbour of everything else. This is what a
//!   change that adds one value should run. Naming every dimension
//!   (and `salt=<n>` where a combination printed one) replays one
//!   combination.
//! - `SUPERFUZZ_NEIGHBOURS=0` and `SUPERFUZZ_TRIPLES=0` leave out those
//!   parts of the covering set.
//! - `SUPERFUZZ_PLAN_ONLY=1` builds the covering set, prints its size
//!   and what it could not make, and runs nothing: what adding a value
//!   costs.
//! - `SUPERFUZZ_THREADS`: the combinations run on this many threads
//!   (default: the machine's parallelism). Each combination's checks
//!   run on one thread, in full: every engine and provenance mode the
//!   fuzzer sweeps.
//! - `SUPERFUZZ_SEEDS`: seeds per combination, default 1.
//! - `SUPERFUZZ_REPORT`: a file to write every violation to, or a
//!   directory to write them to as `<name>.txt`.
//!
//! A combination's seed is a function of its values (and its salt) and
//! the fuzzer's base seed, never of its position, so the same
//! combination draws the same program in every tier and in a focused
//! run.
//!
//! # Output
//!
//! A run prints its plan, a progress line every five seconds, its
//! summary and its violations, and nothing else. The failures a check
//! provokes and catches are its own to report: [`cover`] turns on
//! polydat's downstream panic reporting
//! (`set_panic_reporting_downstream`) and keeps the process's panic
//! hook quiet while a check runs, so none of them is printed. A panic
//! that escapes a check is a violation of its combination, with the
//! panic's message whole. At the end the run prints the combinations it ran by part, the
//! values, pairs and triples effectively covered of the space's, the
//! count of combinations each named check was made on, the time and
//! the seeds, and the violations, the first 30,000 characters of them.

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The default count of random combinations the deep tier adds.
pub const DEFAULT_MAX_COMBINATIONS: u64 = 1000;
/// The default wall time of the deep tier, in seconds.
pub const DEFAULT_MAX_SECONDS: u64 = 600;
/// Candidates built per combination of the covering array.
const CANDIDATES: usize = 3;
/// Random completions tried for a target no candidate exercises.
const RANDOM_TRIES: usize = 48;
/// Rounds of repair after the covering set has run.
const REPAIR_ROUNDS: u64 = 8;
/// Combinations that ran a repair tries to graft a target onto.
const GRAFTS: usize = 16;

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

/// The seed of the `k`th run of the combination with key `key`
/// ([`Combo::key`]), decorrelated from `base` by a splitmix64
/// finalizer so neighbouring combinations draw unrelated tails.
pub fn seed_for(base: u64, key: u64, k: u64) -> u64 {
    let mut z = base
        .wrapping_add(key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(k.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The key of a combination: its values and salt folded together, so
/// the combination's seed follows from what it is.
pub fn key_of(values: &[usize], salt: u64) -> u64 {
    values
        .iter()
        .fold(seed_for(0x5EED_C0DE, salt, 0), |acc, &v| {
            seed_for(acc, v as u64 + 1, 1)
        })
}

/// A small deterministic generator for the construction.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        seed_for(self.0, 0, 0)
    }
    fn below(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// One dimension: its name and the names of its values.
#[derive(Clone, Debug)]
pub struct Dim {
    pub name: &'static str,
    pub values: Vec<String>,
}

/// A pair of values of two dimensions, or a triple of three, as
/// [`Space::exclude`] and [`Space::forbid`] are asked about it.
#[derive(Clone, Copy, Debug)]
pub struct Tuple<'a> {
    parts: &'a [(usize, usize)],
}

impl Tuple<'_> {
    /// The value of dimension `dim`, when it is one of the tuple's.
    pub fn get(&self, dim: usize) -> Option<usize> {
        self.parts.iter().find(|(d, _)| *d == dim).map(|(_, v)| *v)
    }

    /// The values of `x` and `y`, when the tuple holds both
    /// dimensions, in that order.
    pub fn of(&self, x: usize, y: usize) -> Option<(usize, usize)> {
        if x == y {
            return None;
        }
        Some((self.get(x)?, self.get(y)?))
    }

    /// The values of `x`, `y` and `z`, when the tuple is a triple of
    /// those dimensions.
    pub fn of3(&self, x: usize, y: usize, z: usize) -> Option<(usize, usize, usize)> {
        Some((self.get(x)?, self.get(y)?, self.get(z)?))
    }
}

type Exclusion = Box<dyn Fn(&Tuple) -> Option<&'static str> + Sync>;
type Predictor = Box<dyn Fn(&[usize], u64) -> Vec<usize> + Sync>;

/// A superfuzz's combinatoric space: its dimensions, the pairs of
/// values no program can exercise together, the groups of dimensions
/// covered three at a time, and the predictor of the dimensions a
/// combination leaves idle.
pub struct Space {
    pub name: &'static str,
    pub dims: Vec<Dim>,
    exclusions: Vec<Exclusion>,
    forbidden: Vec<Exclusion>,
    groups: Vec<Vec<usize>>,
    predictor: Option<Predictor>,
    /// Neighbours per sole cover ([`Space::neighbours`]).
    per_row: usize,
    /// The fuzzer's base seed, printed for replay ([`Space::seeded`]).
    base: u64,
}

impl Space {
    /// A space of `dims`, each a name and a count of values, the values
    /// named by their index until [`Space::names`] names them.
    pub fn new(name: &'static str, dims: &[(&'static str, usize)]) -> Self {
        assert!(
            dims.iter().all(|d| d.1 > 0),
            "a superfuzz dimension has no values: {dims:?}"
        );
        Space {
            name,
            dims: dims
                .iter()
                .map(|&(name, n)| Dim {
                    name,
                    values: (0..n).map(|v| v.to_string()).collect(),
                })
                .collect(),
            exclusions: Vec::new(),
            forbidden: Vec::new(),
            groups: Vec::new(),
            predictor: None,
            per_row: 1,
            base: 0,
        }
    }

    /// The base seed the fuzzer draws each combination's seed from
    /// (its `FUZZ_SEED`), which the run prints.
    pub fn seeded(mut self, base: u64) -> Self {
        self.base = base;
        self
    }

    /// The neighbours the covering set adds per combination that is the
    /// only cover of some target (default 1; `SUPERFUZZ_NEIGHBOURS`
    /// overrides it, `all` for one per dimension).
    pub fn neighbours(mut self, per_row: usize) -> Self {
        self.per_row = per_row;
        self
    }

    /// The index of the dimension named `name`.
    pub fn dim(&self, name: &str) -> usize {
        self.dims
            .iter()
            .position(|d| d.name == name)
            .unwrap_or_else(|| panic!("{}: no dimension `{name}`", self.name))
    }

    /// Names the values of dimension `dim` (a name, in reports, beside
    /// the index).
    pub fn names<S: ToString>(mut self, dim: &str, names: impl IntoIterator<Item = S>) -> Self {
        let d = self.dim(dim);
        let names: Vec<String> = names.into_iter().map(|s| s.to_string()).collect();
        assert_eq!(
            names.len(),
            self.dims[d].values.len(),
            "{}: dimension `{dim}` names {} values and has {}",
            self.name,
            names.len(),
            self.dims[d].values.len()
        );
        self.dims[d].values = names;
        self
    }

    /// Excludes the pairs, and the triples of an interacting group,
    /// `rule` gives a reason for: values no program of the space can
    /// exercise together. An excluded pair or triple is not a target; a
    /// combination may still hold it. A triple is excluded with any of
    /// its pairs.
    pub fn exclude(
        mut self,
        rule: impl Fn(&Tuple) -> Option<&'static str> + Sync + 'static,
    ) -> Self {
        self.exclusions.push(Box::new(rule));
        self
    }

    /// Forbids the pairs `rule` gives a reason for: no combination of
    /// the space holds one, because a program holding it never runs
    /// (it is refused, as the fuzzer's own checks require). A forbidden
    /// pair is no target either.
    pub fn forbid(
        mut self,
        rule: impl Fn(&Tuple) -> Option<&'static str> + Sync + 'static,
    ) -> Self {
        self.forbidden.push(Box::new(rule));
        self
    }

    /// Marks the named dimensions as interacting: every triple of
    /// values of three of them, none of whose pairs is excluded, is
    /// covered too.
    pub fn interacting(mut self, dims: &[&str]) -> Self {
        let group: Vec<usize> = dims.iter().map(|d| self.dim(d)).collect();
        assert!(
            group.len() >= 3,
            "an interacting group names three dimensions or more"
        );
        self.groups.push(group);
        self
    }

    /// The predictor: the dimensions, by index, that the program of the
    /// combination `values` with key `key` leaves idle, from its
    /// generated text alone (no compile). The construction counts a
    /// value as covered only where the predictor says it is exercised.
    pub fn predict(mut self, idle: impl Fn(&[usize], u64) -> Vec<usize> + Sync + 'static) -> Self {
        self.predictor = Some(Box::new(idle));
        self
    }

    /// The groups of [`Space::interacting`], by dimension index.
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.groups
    }

    fn excluded(&self, a: (usize, usize), b: (usize, usize)) -> Option<&'static str> {
        let parts = [a, b];
        let p = Tuple { parts: &parts };
        self.forbids(a, b)
            .or_else(|| self.exclusions.iter().find_map(|r| r(&p)))
    }

    /// The reason a triple, none of whose pairs is excluded, is.
    fn excluded3(&self, parts: &[(usize, usize); 3]) -> Option<&'static str> {
        let p = Tuple { parts };
        self.exclusions.iter().find_map(|r| r(&p))
    }

    fn forbids(&self, a: (usize, usize), b: (usize, usize)) -> Option<&'static str> {
        let parts = [a, b];
        let p = Tuple { parts: &parts };
        self.forbidden.iter().find_map(|r| r(&p))
    }

    /// Whether a combination holds no forbidden pair.
    pub fn admits(&self, values: &[usize]) -> bool {
        (0..values.len()).all(|a| {
            (a + 1..values.len()).all(|b| self.forbids((a, values[a]), (b, values[b])).is_none())
        })
    }

    fn idle(&self, values: &[usize], key: u64) -> Vec<usize> {
        self.predictor
            .as_ref()
            .map_or(Vec::new(), |p| p(values, key))
    }

    /// `name=value`, the value by index and name.
    pub fn show(&self, dim: usize, v: usize) -> String {
        let d = &self.dims[dim];
        if d.values[v] == v.to_string() {
            format!("{}={v}", d.name)
        } else {
            format!("{}={v} ({})", d.name, d.values[v])
        }
    }

    /// The combination as `name=value ...`, by index.
    pub fn tag(&self, values: &[usize]) -> String {
        self.dims
            .iter()
            .zip(values)
            .map(|(d, v)| format!("{}={v}", d.name))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The `SUPERFUZZ_FOCUS` that replays the combination.
    pub fn replay(&self, values: &[usize], salt: u64) -> String {
        let mut parts: Vec<String> = self
            .dims
            .iter()
            .zip(values)
            .map(|(d, v)| format!("{}={v}", d.name))
            .collect();
        if salt != 0 {
            parts.push(format!("salt={salt}"));
        }
        format!("SUPERFUZZ_FOCUS={}", parts.join(","))
    }

    /// The value of `dim` that `text` names: its index, its name, or a
    /// part of its name only one value holds.
    fn parse_value(&self, dim: usize, text: &str) -> Result<usize, String> {
        let d = &self.dims[dim];
        if let Ok(v) = text.parse::<usize>()
            && v < d.values.len()
        {
            return Ok(v);
        }
        if let Some(v) = d.values.iter().position(|n| n == text) {
            return Ok(v);
        }
        let hits: Vec<usize> = (0..d.values.len())
            .filter(|&v| d.values[v].contains(text))
            .collect();
        match hits.as_slice() {
            [v] => Ok(*v),
            [] => Err(format!("dimension `{}` has no value `{text}`", d.name)),
            _ => Err(format!(
                "`{text}` names {} values of dimension `{}`: {}",
                hits.len(),
                d.name,
                hits.iter()
                    .map(|&v| self.show(dim, v))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// The domain of each dimension under `SUPERFUZZ_FOCUS`-style
    /// `focus` text, and the salt it names.
    pub fn focus(&self, focus: &str) -> Result<(Vec<Vec<usize>>, u64), String> {
        let mut domains: Vec<Vec<usize>> = self
            .dims
            .iter()
            .map(|d| (0..d.values.len()).collect())
            .collect();
        let mut named: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut salt = 0;
        for part in focus.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (dim, value) = part
                .split_once('=')
                .ok_or_else(|| format!("`{part}` is not `<dimension>=<value>`"))?;
            if dim.trim() == "salt" {
                salt = value
                    .trim()
                    .parse()
                    .map_err(|_| format!("salt `{value}` is not a number"))?;
                continue;
            }
            let d = self
                .dims
                .iter()
                .position(|x| x.name == dim.trim())
                .ok_or_else(|| {
                    format!(
                        "no dimension `{dim}`; the dimensions are {}",
                        self.dims
                            .iter()
                            .map(|d| d.name)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            let v = self.parse_value(d, value.trim())?;
            let entry = named.entry(d).or_default();
            if !entry.contains(&v) {
                entry.push(v);
            }
        }
        for (d, values) in named {
            domains[d] = values;
        }
        Ok((domains, salt))
    }
}

/// One combination to run: its values, its salt, and its key, from
/// which its seeds follow ([`seed_for`]).
#[derive(Clone, Debug)]
pub struct Combo {
    /// Its position in the run.
    pub index: u64,
    pub values: Vec<usize>,
    pub salt: u64,
    pub key: u64,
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

/// A target of the design: a pair of values, or a triple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Target {
    Pair([(usize, usize); 2]),
    Triple([(usize, usize); 3]),
}

impl Target {
    fn parts(&self) -> &[(usize, usize)] {
        match self {
            Target::Pair(p) => p,
            Target::Triple(t) => t,
        }
    }

    fn held_by(&self, values: &[usize], idle: &[usize]) -> bool {
        self.parts()
            .iter()
            .all(|&(d, v)| values[d] == v && !idle.contains(&d))
    }
}

/// The targets of a space under its domains: the pairs not excluded,
/// the triples of its interacting groups none of whose pairs is, and
/// the values every pair of which is excluded.
pub struct Targets {
    pairs: Vec<Target>,
    triples: Vec<Target>,
    /// Pairs the space's exclusions remove, by reason.
    excluded: BTreeMap<&'static str, u64>,
    /// Triples, none of whose pairs is excluded, the exclusions
    /// remove, by reason.
    excluded3: BTreeMap<&'static str, u64>,
    /// Values every pair of which is excluded, so no program can
    /// exercise them beside any other dimension.
    dead: Vec<(usize, usize)>,
    pair_total: u64,
}

impl Targets {
    pub fn new(space: &Space, domains: &[Vec<usize>], triples: bool) -> Self {
        let n = space.dims.len();
        let mut pairs = Vec::new();
        let mut excluded: BTreeMap<&'static str, u64> = BTreeMap::new();
        let mut live_values: HashSet<(usize, usize)> = HashSet::new();
        let mut ok: HashSet<[(usize, usize); 2]> = HashSet::new();
        let mut pair_total = 0;
        for a in 0..n {
            for b in a + 1..n {
                for &va in &domains[a] {
                    for &vb in &domains[b] {
                        pair_total += 1;
                        match space.excluded((a, va), (b, vb)) {
                            Some(why) => *excluded.entry(why).or_default() += 1,
                            None => {
                                pairs.push(Target::Pair([(a, va), (b, vb)]));
                                ok.insert([(a, va), (b, vb)]);
                                live_values.insert((a, va));
                                live_values.insert((b, vb));
                            }
                        }
                    }
                }
            }
        }
        let dead = if n < 2 {
            Vec::new()
        } else {
            (0..n)
                .flat_map(|d| domains[d].iter().map(move |&v| (d, v)))
                .filter(|dv| !live_values.contains(dv))
                .collect()
        };
        let mut found = Vec::new();
        let mut excluded3: BTreeMap<&'static str, u64> = BTreeMap::new();
        if triples {
            let mut seen: HashSet<[usize; 3]> = HashSet::new();
            for group in &space.groups {
                let mut g = group.clone();
                g.sort_unstable();
                g.dedup();
                for i in 0..g.len() {
                    for j in i + 1..g.len() {
                        for k in j + 1..g.len() {
                            let (a, b, c) = (g[i], g[j], g[k]);
                            if !seen.insert([a, b, c]) {
                                continue;
                            }
                            for &va in &domains[a] {
                                for &vb in &domains[b] {
                                    if !ok.contains(&[(a, va), (b, vb)]) {
                                        continue;
                                    }
                                    for &vc in &domains[c] {
                                        if !ok.contains(&[(a, va), (c, vc)])
                                            || !ok.contains(&[(b, vb), (c, vc)])
                                        {
                                            continue;
                                        }
                                        let t = [(a, va), (b, vb), (c, vc)];
                                        match space.excluded3(&t) {
                                            Some(why) => {
                                                *excluded3.entry(why).or_default() += 1;
                                            }
                                            None => found.push(Target::Triple(t)),
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Targets {
            pairs,
            triples: found,
            excluded,
            excluded3,
            dead,
            pair_total,
        }
    }

    fn all(&self) -> impl Iterator<Item = &Target> {
        self.pairs.iter().chain(&self.triples)
    }
}

/// The greedy covering construction over a space's domains.
pub struct Design<'s> {
    space: &'s Space,
    domains: Vec<Vec<usize>>,
    /// Uncovered pair targets, indexed densely.
    need_pair: Vec<bool>,
    /// Forbidden pairs, indexed as `need_pair`.
    forbid_pair: Vec<bool>,
    /// In repair, the pairs some effective combination has held,
    /// indexed as `need_pair`: a repair combination is built of them
    /// where it can be, so it runs as those did.
    good_pair: Option<Vec<bool>>,
    pair_base: Vec<Vec<usize>>,
    /// Uncovered triple targets.
    need_triple: HashSet<[(usize, usize); 3]>,
    /// The groups' dimension triples, for scoring.
    triple_dims: Vec<[usize; 3]>,
    draw: Draw,
}

impl<'s> Design<'s> {
    fn new(space: &'s Space, domains: &[Vec<usize>], targets: &[Target]) -> Self {
        let n = space.dims.len();
        let sizes: Vec<usize> = space.dims.iter().map(|d| d.values.len()).collect();
        let mut pair_base = vec![vec![0; n]; n];
        let mut at = 0;
        for a in 0..n {
            for b in a + 1..n {
                pair_base[a][b] = at;
                at += sizes[a] * sizes[b];
            }
        }
        let mut d = Design {
            space,
            domains: domains.to_vec(),
            need_pair: vec![false; at],
            forbid_pair: vec![false; at],
            good_pair: None,
            pair_base,
            need_triple: HashSet::new(),
            triple_dims: Vec::new(),
            draw: Draw(0xC0FE_5EED),
        };
        let mut dims3: HashSet<[usize; 3]> = HashSet::new();
        for t in targets {
            match t {
                Target::Pair([x, y]) => {
                    let i = d.pair_index(*x, *y);
                    d.need_pair[i] = true;
                }
                Target::Triple(t) => {
                    d.need_triple.insert(*t);
                    dims3.insert([t[0].0, t[1].0, t[2].0]);
                }
            }
        }
        d.triple_dims = dims3.into_iter().collect();
        d.triple_dims.sort_unstable();
        if !space.forbidden.is_empty() {
            for a in 0..n {
                for b in a + 1..n {
                    for va in 0..sizes[a] {
                        for vb in 0..sizes[b] {
                            if space.forbids((a, va), (b, vb)).is_some() {
                                let i = d.pair_index((a, va), (b, vb));
                                d.forbid_pair[i] = true;
                            }
                        }
                    }
                }
            }
        }
        d
    }

    fn pair_index(&self, x: (usize, usize), y: (usize, usize)) -> usize {
        let (x, y) = if x.0 < y.0 { (x, y) } else { (y, x) };
        let nb = self.space.dims[y.0].values.len();
        self.pair_base[x.0][y.0] + x.1 * nb + y.1
    }

    fn needs(&self, t: &Target) -> bool {
        match t {
            Target::Pair([x, y]) => self.need_pair[self.pair_index(*x, *y)],
            Target::Triple(t) => self.need_triple.contains(t),
        }
    }

    /// The uncovered targets `values` exercises, `idle` its idle
    /// dimensions.
    fn gain(&self, values: &[usize], idle: &[usize]) -> Vec<Target> {
        let n = values.len();
        let mut out = Vec::new();
        for a in 0..n {
            if idle.contains(&a) {
                continue;
            }
            for b in a + 1..n {
                if idle.contains(&b) {
                    continue;
                }
                if self.need_pair[self.pair_index((a, values[a]), (b, values[b]))] {
                    out.push(Target::Pair([(a, values[a]), (b, values[b])]));
                }
            }
        }
        for &[a, b, c] in &self.triple_dims {
            if [a, b, c].iter().any(|d| idle.contains(d)) {
                continue;
            }
            let t = [(a, values[a]), (b, values[b]), (c, values[c])];
            if self.need_triple.contains(&t) {
                out.push(Target::Triple(t));
            }
        }
        out
    }

    fn mark(&mut self, covered: &[Target]) {
        for t in covered {
            match t {
                Target::Pair([x, y]) => {
                    let i = self.pair_index(*x, *y);
                    self.need_pair[i] = false;
                }
                Target::Triple(t) => {
                    self.need_triple.remove(t);
                }
            }
        }
    }

    /// A completion of `seed`'s values, each further dimension taking
    /// the value of its domain that covers most uncovered targets
    /// against those already placed, ties broken by the draw; or, with
    /// `random`, a value drawn from its domain.
    fn complete(&mut self, start: &[(usize, usize)], random: bool) -> Option<Vec<usize>> {
        let n = self.space.dims.len();
        let mut values: Vec<Option<usize>> = vec![None; n];
        for &(d, v) in start {
            values[d] = Some(v);
        }
        let mut order: Vec<usize> = (0..n).filter(|&d| values[d].is_none()).collect();
        for i in (1..order.len()).rev() {
            let j = self.draw.below(i + 1);
            order.swap(i, j);
        }
        for d in order {
            let domain: Vec<usize> = self.domains[d]
                .iter()
                .copied()
                .filter(|&x| {
                    values.iter().enumerate().all(|(e, v)| {
                        v.is_none_or(|v| {
                            e == d || !self.forbid_pair[self.pair_index((d, x), (e, v))]
                        })
                    })
                })
                .collect();
            if domain.is_empty() {
                return None;
            }
            // In repair, the values every pair of which with those placed
            // has run in an effective combination, where there are any.
            let domain = match &self.good_pair {
                Some(good) => {
                    let proven: Vec<usize> = domain
                        .iter()
                        .copied()
                        .filter(|&x| {
                            values.iter().enumerate().all(|(e, v)| {
                                v.is_none_or(|v| good[self.pair_index((d, x), (e, v))])
                            })
                        })
                        .collect();
                    if proven.is_empty() { domain } else { proven }
                }
                None => domain,
            };
            let pick = if random || domain.len() == 1 {
                domain[self.draw.below(domain.len())]
            } else {
                let mut best = Vec::new();
                let mut best_score = 0usize;
                for &x in &domain {
                    let mut score = 0;
                    for (e, v) in values.iter().enumerate() {
                        if let Some(v) = v
                            && self.need_pair[self.pair_index((d, x), (e, *v))]
                        {
                            score += 1;
                        }
                    }
                    for &dims in &self.triple_dims {
                        if !dims.contains(&d) {
                            continue;
                        }
                        let others: Vec<usize> = dims.iter().copied().filter(|&e| e != d).collect();
                        if let (Some(v1), Some(v2)) = (values[others[0]], values[others[1]]) {
                            let mut t = [(d, x), (others[0], v1), (others[1], v2)];
                            t.sort_unstable();
                            if self.need_triple.contains(&t) {
                                score += 1;
                            }
                        }
                    }
                    if score > best_score || best.is_empty() {
                        if score > best_score {
                            best.clear();
                        }
                        best_score = best_score.max(score);
                        best.push(x);
                    } else if score == best_score {
                        best.push(x);
                    }
                }
                best[self.draw.below(best.len())]
            };
            values[d] = Some(pick);
        }
        Some(values.into_iter().map(|v| v.unwrap_or(0)).collect())
    }

    /// Repair combinations grafted onto combinations that ran: for each
    /// target of `targets` still needed, the effective combinations of
    /// `ran` that already hold most of its values, best first (up to
    /// [`GRAFTS`] of them), each with the target's values put in, the
    /// first the space admits and whose program exercises the target
    /// kept, leaving out the combinations of `tried` (every one run so
    /// far, which a kept graft joins). A combination one or two values
    /// away from one that ran runs far more often than one completed
    /// afresh. The targets no graft covered are returned for
    /// [`Design::build`].
    fn graft(
        &mut self,
        targets: &[Target],
        ran: &[&[usize]],
        tried: &mut HashSet<Vec<usize>>,
        salt: u64,
    ) -> (Vec<(Vec<usize>, u64)>, Vec<Target>) {
        let mut rows = Vec::new();
        let mut rest = Vec::new();
        for t in targets {
            if !self.needs(t) {
                continue;
            }
            let mut near: Vec<(usize, usize)> = ran
                .iter()
                .enumerate()
                .map(|(i, r)| (t.parts().iter().filter(|&&(d, v)| r[d] == v).count(), i))
                .collect();
            near.sort_by_key(|&(matched, i)| (std::cmp::Reverse(matched), i));
            let mut done = false;
            let grafts = near.iter().map(|&(_, i)| {
                let mut values = ran[i].to_vec();
                for &(d, v) in t.parts() {
                    values[d] = v;
                }
                values
            });
            // A graft already run (in any round) is not run again, so
            // each round tries other combinations near the target.
            let fresh = grafts.filter(|values| !tried.contains(values));
            for values in fresh.take(GRAFTS) {
                if !self.space.admits(&values) {
                    continue;
                }
                let idle = self.space.idle(&values, key_of(&values, salt));
                if t.held_by(&values, &idle) {
                    let gain = self.gain(&values, &idle);
                    self.mark(&gain);
                    tried.insert(values.clone());
                    rows.push((values, salt));
                    done = true;
                    break;
                }
            }
            if !done {
                rest.push(*t);
            }
        }
        (rows, rest)
    }

    /// Combinations covering every target of `targets` still needed,
    /// salted with `salt`, each one's exercised targets credited by
    /// the space's predictor; the targets no candidate exercised.
    fn build(&mut self, targets: &[Target], salt: u64) -> (Vec<(Vec<usize>, u64)>, Vec<Target>) {
        let mut rows = Vec::new();
        let mut unmade = Vec::new();
        for t in targets {
            if !self.needs(t) {
                continue;
            }
            let mut best: Option<(Vec<usize>, Vec<Target>)> = None;
            for attempt in 0..CANDIDATES + RANDOM_TRIES {
                if attempt >= CANDIDATES && best.is_some() {
                    break;
                }
                let Some(values) = self.complete(t.parts(), attempt >= CANDIDATES) else {
                    continue;
                };
                let idle = self.space.idle(&values, key_of(&values, salt));
                if !t.held_by(&values, &idle) {
                    continue;
                }
                let gain = self.gain(&values, &idle);
                if best.as_ref().is_none_or(|(_, g)| gain.len() > g.len()) {
                    best = Some((values, gain));
                }
            }
            match best {
                Some((values, gain)) => {
                    self.mark(&gain);
                    rows.push((values, salt));
                }
                None => {
                    self.mark(std::slice::from_ref(t));
                    unmade.push(*t);
                }
            }
        }
        (rows, unmade)
    }
}

/// The covering set of a space under its domains: the pairwise rows,
/// the three-way rows, the neighbours, and what could not be made.
pub struct Plan {
    pub pairwise: Vec<(Vec<usize>, u64)>,
    pub threeway: Vec<(Vec<usize>, u64)>,
    pub neighbours: Vec<(Vec<usize>, u64)>,
    unmade: Vec<Target>,
}

impl Plan {
    pub fn new(
        space: &Space,
        domains: &[Vec<usize>],
        targets: &Targets,
        salt: u64,
        neighbours: usize,
    ) -> Plan {
        let mut design = Design::new(space, domains, &targets.all().copied().collect::<Vec<_>>());
        let (pairwise, mut unmade) = design.build(&targets.pairs, salt);
        let (threeway, unmade3) = design.build(&targets.triples, salt);
        unmade.extend(unmade3);
        let mut plan = Plan {
            pairwise,
            threeway,
            neighbours: Vec::new(),
            unmade,
        };
        if neighbours > 0 {
            plan.neighbours = plan.neighbours_of(space, domains, targets, neighbours);
        }
        plan
    }

    /// The neighbours of each combination that is the only one covering
    /// some target: the combination with one dimension stepped to the
    /// next value of its domain (the next the space admits beside the
    /// others, wrapping), in up to `per_row` dimensions of more than one
    /// value, taken in turn from the combination's turn among the sole
    /// covers (the `i`th steps dimension `i`, then `i + 1`, and so on,
    /// modulo the count), those already in the set left out. `per_row`
    /// at the count of dimensions gives every neighbour.
    fn neighbours_of(
        &self,
        space: &Space,
        domains: &[Vec<usize>],
        targets: &Targets,
        per_row: usize,
    ) -> Vec<(Vec<usize>, u64)> {
        let rows: Vec<&(Vec<usize>, u64)> = self.pairwise.iter().chain(&self.threeway).collect();
        let idle: Vec<Vec<usize>> = rows
            .iter()
            .map(|(v, s)| space.idle(v, key_of(v, *s)))
            .collect();
        let mut covers: BTreeMap<Target, (usize, usize)> = BTreeMap::new();
        let wanted: HashSet<&Target> = targets.all().collect();
        for (i, (values, _)) in rows.iter().enumerate() {
            for t in held(space, values, &idle[i]) {
                if wanted.contains(&t) {
                    let e = covers.entry(t).or_insert((i, 0));
                    e.1 += 1;
                }
            }
        }
        let mut sole: Vec<usize> = covers
            .values()
            .filter(|(_, n)| *n == 1)
            .map(|(i, _)| *i)
            .collect();
        sole.sort_unstable();
        sole.dedup();
        let steppable: Vec<usize> = (0..domains.len())
            .filter(|&d| domains[d].len() > 1)
            .collect();
        let mut seen: HashSet<Vec<usize>> = rows.iter().map(|(v, _)| v.clone()).collect();
        let mut out = Vec::new();
        if steppable.is_empty() {
            return out;
        }
        for (turn, i) in sole.into_iter().enumerate() {
            let (values, salt) = rows[i];
            let mut added = 0;
            for k in 0..steppable.len() {
                if added >= per_row {
                    break;
                }
                let d = steppable[(turn + k) % steppable.len()];
                let domain = &domains[d];
                let at = domain.iter().position(|&v| v == values[d]).unwrap_or(0);
                // The next value the space admits beside the rest.
                let next = (1..domain.len()).find_map(|step| {
                    let mut next = values.clone();
                    next[d] = domain[(at + step) % domain.len()];
                    space.admits(&next).then_some(next)
                });
                if let Some(next) = next
                    && seen.insert(next.clone())
                {
                    out.push((next, *salt));
                    added += 1;
                }
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.pairwise.len() + self.threeway.len() + self.neighbours.len()
    }
}

/// Every pair, and every triple of dimensions of three or fewer, that
/// `values` holds with neither dimension idle: candidates for
/// [`Targets`] membership.
fn held(space: &Space, values: &[usize], idle: &[usize]) -> Vec<Target> {
    let n = values.len();
    let mut out = Vec::new();
    for a in 0..n {
        if idle.contains(&a) {
            continue;
        }
        for b in a + 1..n {
            if !idle.contains(&b) {
                out.push(Target::Pair([(a, values[a]), (b, values[b])]));
            }
        }
    }
    let mut seen: HashSet<[usize; 3]> = HashSet::new();
    for group in &space.groups {
        let mut g = group.clone();
        g.sort_unstable();
        g.dedup();
        for i in 0..g.len() {
            for j in i + 1..g.len() {
                for k in j + 1..g.len() {
                    let dims = [g[i], g[j], g[k]];
                    if dims.iter().any(|d| idle.contains(d)) || !seen.insert(dims) {
                        continue;
                    }
                    out.push(Target::Triple(dims.map(|d| (d, values[d]))));
                }
            }
        }
    }
    out
}

/// The tier a run takes from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Covering,
    Deep {
        max_random: u64,
        max_time: Duration,
        seed: u64,
    },
}

impl Tier {
    pub fn from_env() -> Self {
        let mode = std::env::var("SUPERFUZZ_MODE").unwrap_or_default();
        let budgeted = ["SUPERFUZZ_MAX_COMBINATIONS", "SUPERFUZZ_MAX_SECONDS"]
            .iter()
            .any(|v| std::env::var_os(v).is_some());
        match mode.trim() {
            "covering" => Tier::Covering,
            "deep" => Tier::deep(),
            "" if budgeted => Tier::deep(),
            "" => Tier::Covering,
            other => panic!("SUPERFUZZ_MODE is `covering` or `deep`, not `{other}`"),
        }
    }

    fn deep() -> Self {
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        Tier::Deep {
            max_random: env_nonzero("SUPERFUZZ_MAX_COMBINATIONS", DEFAULT_MAX_COMBINATIONS),
            max_time: Duration::from_secs(env_nonzero(
                "SUPERFUZZ_MAX_SECONDS",
                DEFAULT_MAX_SECONDS,
            )),
            seed: std::env::var("SUPERFUZZ_DEEP_SEED")
                .ok()
                .and_then(|s| {
                    let s = s.trim();
                    s.strip_prefix("0x")
                        .map_or_else(|| s.parse().ok(), |h| u64::from_str_radix(h, 16).ok())
                })
                .unwrap_or_else(|| seed_for(clock, 0, 0)),
        }
    }
}

fn flag(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("0") | Some("false") | Some("no") => false,
        Some("1") | Some("true") | Some("yes") => true,
        _ => default,
    }
}

/// The wall time between two progress lines of a run.
const PROGRESS_EVERY: Duration = Duration::from_secs(5);

thread_local! {
    /// Whether this thread is running a combination's check, whose
    /// failures the check catches and reports itself, so the panic hook
    /// prints none of them ([`quiet_checks`]).
    static IN_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Send the failures a check provokes and catches to the check alone:
/// polydat reports a node's failure downstream, in the panic or error
/// the check receives, rather than through the panic hook
/// (`set_panic_reporting_downstream`), and the process's panic hook
/// prints nothing for a panic raised while a check runs on this thread
/// ([`IN_CHECK`]). Every other panic is printed as before. Installed
/// once per process.
fn quiet_checks() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        polydat::set_panic_reporting_downstream(true);
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !IN_CHECK.with(|c| c.get()) {
                previous(info);
            }
        }));
    });
}

/// `check` on `combo`, with the panic hook quiet while it runs
/// ([`quiet_checks`]). A panic that escapes the check, which it did not
/// expect, is a violation of the combination with the panic's whole
/// message, so the run reports it where it reports every other.
fn checked(check: &(dyn Fn(&Combo) -> Outcome + Sync), combo: &Combo) -> Outcome {
    IN_CHECK.with(|c| c.set(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(combo)));
    IN_CHECK.with(|c| c.set(false));
    result.unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "a panic with no message".to_string());
        Outcome {
            violations: vec![format!(
                "combination {} (values {:?}, salt {}): the check panicked: {message}",
                combo.index, combo.values, combo.salt
            )],
            effective: true,
            idle: Vec::new(),
            checks: Vec::new(),
        }
    })
}

/// One combination's outcome, kept for the coverage count.
struct Ran {
    combo: Combo,
    outcome: Outcome,
}

/// Run `check` on each combination `next` gives for indices from
/// `from`, on `threads` threads, until `next` gives none, `limit`
/// combinations have run, or `deadline` passes; `start` and
/// `violations_so_far` are the run's, for its progress lines.
#[allow(clippy::too_many_arguments)]
fn execute(
    name: &str,
    threads: usize,
    from: u64,
    limit: u64,
    deadline: Option<Instant>,
    start: Instant,
    next: &(dyn Fn(u64) -> Option<(Vec<usize>, u64)> + Sync),
    check: &(dyn Fn(&Combo) -> Outcome + Sync),
    violations_so_far: &AtomicUsize,
) -> Vec<Ran> {
    let taken = AtomicU64::new(0);
    let done = AtomicU64::new(0);
    // Milliseconds since `start` at the last progress line.
    let last_line = AtomicU64::new(start.elapsed().as_millis() as u64);
    let out: Mutex<Vec<Ran>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            std::thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(scope, || {
                    loop {
                        if deadline.is_some_and(|d| Instant::now() >= d) {
                            break;
                        }
                        let i = taken.fetch_add(1, Ordering::SeqCst);
                        if i >= limit {
                            break;
                        }
                        let Some((values, salt)) = next(i) else {
                            break;
                        };
                        let combo = Combo {
                            index: from + i,
                            key: key_of(&values, salt),
                            values,
                            salt,
                        };
                        let outcome = checked(check, &combo);
                        violations_so_far.fetch_add(outcome.violations.len(), Ordering::SeqCst);
                        out.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(Ran { combo, outcome });
                        let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                        // One progress line per `PROGRESS_EVERY` of
                        // wall time, from whichever thread passes it.
                        let now = start.elapsed().as_millis() as u64;
                        let last = last_line.load(Ordering::SeqCst);
                        if now >= last + PROGRESS_EVERY.as_millis() as u64
                            && last_line
                                .compare_exchange(last, now, Ordering::SeqCst, Ordering::SeqCst)
                                .is_ok()
                        {
                            eprintln!(
                                "{name}: {} combinations in {:.1}s, {} violation(s) so far",
                                from + n,
                                start.elapsed().as_secs_f64(),
                                violations_so_far.load(Ordering::SeqCst)
                            );
                        }
                    }
                })
                .expect("a superfuzz thread starts");
        }
    });
    let mut out = out.into_inner().unwrap_or_else(|e| e.into_inner());
    out.sort_by_key(|r| r.combo.index);
    out
}

/// [`cover`] for a check every combination of which is effective and
/// exercises every dimension: one that reports violations only.
pub fn cover_plain(space: Space, check: impl Fn(&Combo) -> Vec<String> + Sync) {
    cover(space, |c| Outcome {
        violations: check(c),
        effective: true,
        idle: Vec::new(),
        checks: Vec::new(),
    });
}

/// [`cover`] over a space of `dims` (name, size) with no rules, for a
/// check written against values and a key (the combination's
/// [`Combo::key`], which [`seed_for`] takes). The check runs on one
/// thread at a time; a superfuzz that can run its checks in parallel
/// builds a [`Space`] and calls [`cover`].
pub fn run_effective(
    name: &'static str,
    dims: &[(&'static str, usize)],
    check: impl FnMut(&[usize], u64) -> Outcome + Send,
) {
    let check = Mutex::new(check);
    cover(Space::new(name, dims), |c| {
        (check.lock().unwrap_or_else(|e| e.into_inner()))(&c.values, c.key)
    });
}

/// [`run_effective`] for a check that reports violations only.
pub fn run(
    name: &'static str,
    dims: &[(&'static str, usize)],
    mut check: impl FnMut(&[usize], u64) -> Vec<String> + Send,
) {
    run_effective(name, dims, move |v, key| Outcome {
        violations: check(v, key),
        effective: true,
        idle: Vec::new(),
        checks: Vec::new(),
    });
}

/// The neighbours per sole cover: `SUPERFUZZ_NEIGHBOURS` (a count, or
/// `all` for one per dimension), else the space's own setting.
fn neighbours_per_row(space: &Space) -> usize {
    match std::env::var("SUPERFUZZ_NEIGHBOURS")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("all") => space.dims.len(),
        Some(n) => n.parse().unwrap_or(space.per_row),
        None => space.per_row,
    }
}

/// Run the tier the environment names over `space`: the covering set
/// (or the focused one), repaired, and in the deep tier random
/// combinations after it, each through `check`; then print the
/// coverage and fail on any violation and on any value, pair or
/// triple of the space no combination exercised.
pub fn cover(space: Space, check: impl Fn(&Combo) -> Outcome + Sync) {
    let name = space.name;
    quiet_checks();
    let tier = Tier::from_env();
    let threads = env_nonzero(
        "SUPERFUZZ_THREADS",
        std::thread::available_parallelism().map_or(1, |n| n.get() as u64),
    ) as usize;
    let focus = std::env::var("SUPERFUZZ_FOCUS").unwrap_or_default();
    let (domains, focus_salt) = space
        .focus(&focus)
        .unwrap_or_else(|e| panic!("{name}: SUPERFUZZ_FOCUS: {e}"));
    let start = Instant::now();
    let targets = Targets::new(&space, &domains, flag("SUPERFUZZ_TRIPLES", true));
    let plan = Plan::new(
        &space,
        &domains,
        &targets,
        focus_salt,
        neighbours_per_row(&space),
    );
    let built = start.elapsed().as_secs_f64();
    let sizes: Vec<String> = space
        .dims
        .iter()
        .zip(&domains)
        .map(|(d, dom)| {
            if dom.len() == d.values.len() {
                format!("{} {}", d.name, dom.len())
            } else {
                format!("{} {} of {}", d.name, dom.len(), d.values.len())
            }
        })
        .collect();
    eprintln!(
        "{name}: dimensions {}; {} pairs, {} excluded by the space's rules, {} triples over {} \
         interacting group(s)",
        sizes.join(", "),
        targets.pair_total,
        targets.excluded.values().sum::<u64>(),
        targets.triples.len(),
        space.groups.len()
    );
    eprintln!(
        "{name}: tier {}; covering set of {} combinations ({} pairwise, {} three-way, {} \
         neighbours) built in {built:.1}s; {threads} thread(s){}",
        match tier {
            Tier::Covering => "covering",
            Tier::Deep { .. } => "deep",
        },
        plan.len(),
        plan.pairwise.len(),
        plan.threeway.len(),
        plan.neighbours.len(),
        if focus.trim().is_empty() {
            String::new()
        } else {
            format!("; focus {focus}")
        }
    );
    if flag("SUPERFUZZ_PLAN_ONLY", false) {
        // The set is built and not run: what a change to a dimension
        // costs, and what the design cannot make.
        let unmade: Vec<String> = plan.unmade.iter().map(|t| show_target(&space, t)).collect();
        eprintln!(
            "{name}: SUPERFUZZ_PLAN_ONLY: nothing run; {} target(s) the design could not make{}{}",
            unmade.len(),
            if unmade.is_empty() { "" } else { ": " },
            unmade.join("; ")
        );
        return;
    }
    let violations_so_far = AtomicUsize::new(0);
    let rows: Vec<(Vec<usize>, u64)> = plan
        .pairwise
        .iter()
        .chain(&plan.threeway)
        .chain(&plan.neighbours)
        .cloned()
        .collect();
    let mut ran = execute(
        name,
        threads,
        0,
        u64::MAX,
        None,
        start,
        &|i| rows.get(i as usize).cloned(),
        &check,
        &violations_so_far,
    );
    // Repair: the targets the set covered only where they did not run.
    let mut repaired = 0usize;
    let mut unmade = plan.unmade.clone();
    for round in 1..=REPAIR_ROUNDS {
        let missing: Vec<Target> = uncovered(&space, &targets, &ran, &unmade);
        if missing.is_empty() {
            break;
        }
        let mut design = Design::new(&space, &domains, &missing);
        design.draw = Draw(seed_for(0xC0FE_5EED, round, 3));
        let mut good = vec![false; design.need_pair.len()];
        for r in ran.iter().filter(|r| r.outcome.effective) {
            let v = &r.combo.values;
            for a in 0..v.len() {
                for b in a + 1..v.len() {
                    good[design.pair_index((a, v[a]), (b, v[b]))] = true;
                }
            }
        }
        design.good_pair = Some(good);
        let effective: Vec<&[usize]> = ran
            .iter()
            .filter(|r| r.outcome.effective)
            .map(|r| r.combo.values.as_slice())
            .collect();
        let mut tried: HashSet<Vec<usize>> = ran.iter().map(|r| r.combo.values.clone()).collect();
        let (mut fix, rest) = design.graft(&missing, &effective, &mut tried, focus_salt + round);
        let (built, again) = design.build(&rest, focus_salt + round);
        fix.extend(built);
        unmade.extend(again);
        if fix.is_empty() {
            break;
        }
        repaired += fix.len();
        let from = ran.len() as u64;
        ran.extend(execute(
            name,
            threads,
            from,
            u64::MAX,
            None,
            start,
            &|i| fix.get(i as usize).cloned(),
            &check,
            &violations_so_far,
        ));
    }
    let covering = ran.len();
    // The deep tier's random combinations.
    let mut random = 0usize;
    let mut stop = String::new();
    if let Tier::Deep {
        max_random,
        max_time,
        seed,
    } = tier
    {
        let deadline = start + max_time;
        let from = ran.len() as u64;
        // A row drawn uniformly from the domains, redrawn (up to 64
        // times) while it holds a forbidden pair.
        let draw_row = |i: u64| -> Option<(Vec<usize>, u64)> {
            let mut d = Draw(seed_for(seed, i, 7));
            let mut row: Vec<usize> = Vec::new();
            for _ in 0..64 {
                row = domains.iter().map(|dom| dom[d.below(dom.len())]).collect();
                if space.admits(&row) {
                    break;
                }
            }
            Some((row, 0))
        };
        let extra = execute(
            name,
            threads,
            from,
            max_random,
            Some(deadline),
            start,
            &draw_row,
            &check,
            &violations_so_far,
        );
        random = extra.len();
        stop = if random as u64 >= max_random {
            format!(
                "the random combination limit of {max_random} was reached (SUPERFUZZ_MAX_COMBINATIONS)"
            )
        } else {
            format!(
                "the time limit of {}s was reached (SUPERFUZZ_MAX_SECONDS)",
                max_time.as_secs()
            )
        };
        ran.extend(extra);
    }
    report(
        &space,
        &domains,
        &targets,
        &ran,
        &unmade,
        Summary {
            tier,
            covering,
            plan: &plan,
            repaired,
            random,
            stop,
            elapsed: start.elapsed().as_secs_f64(),
        },
    );
}

/// The targets, of `targets` and not of `unmade`, no effective
/// combination of `ran` exercised.
fn uncovered(space: &Space, targets: &Targets, ran: &[Ran], unmade: &[Target]) -> Vec<Target> {
    let mut hit: HashSet<Target> = HashSet::new();
    for r in ran.iter().filter(|r| r.outcome.effective) {
        hit.extend(held(space, &r.combo.values, &r.outcome.idle));
    }
    targets
        .all()
        .filter(|t| !hit.contains(t) && !unmade.contains(t))
        .copied()
        .collect()
}

struct Summary<'p> {
    tier: Tier,
    covering: usize,
    plan: &'p Plan,
    repaired: usize,
    random: usize,
    stop: String,
    elapsed: f64,
}

fn show_target(space: &Space, t: &Target) -> String {
    t.parts()
        .iter()
        .map(|&(d, v)| space.show(d, v))
        .collect::<Vec<_>>()
        .join(" × ")
}

fn report(
    space: &Space,
    domains: &[Vec<usize>],
    targets: &Targets,
    ran: &[Ran],
    unmade: &[Target],
    s: Summary,
) {
    let name = space.name;
    let mut violations: Vec<String> = Vec::new();
    let mut checks: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut effective_count = 0u64;
    let mut hit: HashSet<Target> = HashSet::new();
    let mut values_hit: HashSet<(usize, usize)> = HashSet::new();
    for r in ran {
        if r.outcome.effective {
            effective_count += 1;
            hit.extend(held(space, &r.combo.values, &r.outcome.idle));
            for (d, &v) in r.combo.values.iter().enumerate() {
                if !r.outcome.idle.contains(&d) {
                    values_hit.insert((d, v));
                }
            }
        }
        for c in &r.outcome.checks {
            *checks.entry(c).or_default() += 1;
        }
        if !r.outcome.violations.is_empty() {
            let tag = format!(
                "[combination {}: {}; replay: {}]",
                r.combo.index,
                space.tag(&r.combo.values),
                space.replay(&r.combo.values, r.combo.salt)
            );
            violations.extend(r.outcome.violations.iter().map(|f| format!("{tag} {f}")));
        }
    }
    let all_values: Vec<(usize, usize)> = domains
        .iter()
        .enumerate()
        .flat_map(|(d, dom)| dom.iter().map(move |&v| (d, v)))
        .collect();
    let values_done = all_values.iter().filter(|v| values_hit.contains(v)).count();
    let pairs_done = targets.pairs.iter().filter(|t| hit.contains(t)).count();
    let triples_done = targets.triples.iter().filter(|t| hit.contains(t)).count();
    // The gate, by construction: what no effective combination
    // exercised, by name.
    let missing_values: Vec<String> = all_values
        .iter()
        .filter(|v| !values_hit.contains(v))
        .map(|&(d, v)| space.show(d, v))
        .collect();
    if !missing_values.is_empty() {
        violations.push(format!(
            "these dimension values were never exercised by a combination that compiled and \
             ran: {}",
            missing_values.join(", ")
        ));
    }
    if !targets.dead.is_empty() {
        violations.push(format!(
            "these dimension values are excluded beside every other value, so no combination \
             can exercise them: {}",
            targets
                .dead
                .iter()
                .map(|&(d, v)| space.show(d, v))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let missing: Vec<&Target> = targets.all().filter(|t| !hit.contains(t)).collect();
    if !missing.is_empty() {
        let made_not: Vec<String> = missing
            .iter()
            .filter(|t| unmade.contains(t))
            .map(|t| show_target(space, t))
            .collect();
        let ran_not: Vec<String> = missing
            .iter()
            .filter(|t| !unmade.contains(t))
            .map(|t| show_target(space, t))
            .collect();
        if !made_not.is_empty() {
            violations.push(format!(
                "the design could not make these effective, as no combination it built exercises \
                 both (or all three); exclude them with a reason if no program can: {}",
                made_not.join("; ")
            ));
        }
        if !ran_not.is_empty() {
            violations.push(format!(
                "these were covered, and repaired, only by combinations that did not run or left \
                 one of their dimensions idle: {}",
                ran_not.join("; ")
            ));
        }
    }
    let excluded: String = targets
        .excluded
        .iter()
        .map(|(why, n)| format!("\n{name}:   {n} excluded: {why}"))
        .collect();
    let excluded3: String = targets
        .excluded3
        .iter()
        .map(|(why, n)| format!("\n{name}:   {n} triples excluded: {why}"))
        .collect();
    let deep = match s.tier {
        Tier::Covering => String::new(),
        Tier::Deep { seed, .. } => format!(
            "\n{name}: deep: {} random combination(s) from SUPERFUZZ_DEEP_SEED={seed:#x}; stopped \
             because {}",
            s.random, s.stop
        ),
    };
    eprintln!(
        "{name}: ran {} combinations in {:.1}s: {} covering ({} pairwise, {} three-way, {} \
         neighbours, {} repair){deep}\n{name}: {effective_count} of {} combinations were \
         effective\n{name}: values effective {values_done}/{}, pairs effective \
         {pairs_done}/{} of {} ({} excluded){excluded}\n{name}: triples effective \
         {triples_done}/{}{excluded3}{}\n{name}: {:.1}s; base seed FUZZ_SEED={:#x}{}\n{name}: \
         {} violation(s)",
        ran.len(),
        s.elapsed,
        s.covering,
        s.plan.pairwise.len(),
        s.plan.threeway.len(),
        s.plan.neighbours.len(),
        s.repaired,
        ran.len(),
        all_values.len(),
        targets.pairs.len(),
        targets.pair_total,
        targets.excluded.values().sum::<u64>(),
        targets.triples.len(),
        checks
            .iter()
            .map(|(what, n)| format!("\n{name}: {what}: {n} combination(s)"))
            .collect::<String>(),
        s.elapsed,
        space.base,
        match s.tier {
            Tier::Covering => String::new(),
            Tier::Deep { seed, .. } => format!(", SUPERFUZZ_DEEP_SEED={seed:#x}"),
        },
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
        "{name}: invariants violated ({} failures over {} combinations):\n\n{report}",
        violations.len(),
        ran.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_domains(space: &Space) -> Vec<Vec<usize>> {
        space
            .dims
            .iter()
            .map(|d| (0..d.values.len()).collect())
            .collect()
    }

    fn rows(plan: &Plan) -> Vec<Vec<usize>> {
        plan.pairwise
            .iter()
            .chain(&plan.threeway)
            .map(|(v, _)| v.clone())
            .collect()
    }

    #[test]
    fn the_covering_array_holds_every_pair_once_or_more() {
        let space = Space::new(
            "t",
            &[("a", 3), ("b", 5), ("c", 2), ("d", 4), ("e", 7), ("f", 2)],
        );
        let domains = all_domains(&space);
        let targets = Targets::new(&space, &domains, false);
        let plan = Plan::new(&space, &domains, &targets, 0, 0);
        assert!(plan.unmade.is_empty());
        let rows = rows(&plan);
        for t in &targets.pairs {
            assert!(
                rows.iter().any(|r| t.held_by(r, &[])),
                "{t:?} is not covered"
            );
        }
        // A greedy cover is near the product of the two largest
        // dimensions, far below the full product of 3360.
        assert!(rows.len() >= 35 && rows.len() <= 50, "{} rows", rows.len());
        // The construction is deterministic.
        let again = Plan::new(&space, &domains, &targets, 0, 0);
        assert_eq!(rows, super::tests::rows(&again));
    }

    #[test]
    fn an_excluded_pair_is_no_target_and_a_predicted_idle_one_is_covered_elsewhere() {
        // `b` is only exercised where `a` is 0; the pair a=2 × c=1 can
        // never be.
        let space = Space::new("t", &[("a", 3), ("b", 4), ("c", 3)])
            .exclude(|p| match p.of(0, 2) {
                Some((2, 1)) => Some("a=2 never meets c=1"),
                _ => None,
            })
            .exclude(|p| match p.of(0, 1) {
                Some((a, _)) if a != 0 => Some("b is idle unless a is 0"),
                _ => None,
            })
            .predict(|v, _| if v[0] != 0 { vec![1] } else { Vec::new() });
        let domains = all_domains(&space);
        let targets = Targets::new(&space, &domains, false);
        assert_eq!(targets.excluded.values().sum::<u64>(), 1 + 8);
        assert!(targets.dead.is_empty());
        let plan = Plan::new(&space, &domains, &targets, 0, 0);
        assert!(plan.unmade.is_empty());
        let rows = rows(&plan);
        for t in &targets.pairs {
            assert!(
                rows.iter()
                    .any(|r| t.held_by(r, &if r[0] != 0 { vec![1] } else { vec![] })),
                "{t:?} is not covered where it is exercised"
            );
        }
    }

    #[test]
    fn an_interacting_group_is_covered_three_ways() {
        let space = Space::new("t", &[("a", 3), ("b", 4), ("c", 3), ("d", 5)])
            .interacting(&["a", "b", "c"]);
        let domains = all_domains(&space);
        let targets = Targets::new(&space, &domains, true);
        assert_eq!(targets.triples.len(), 36);
        let plan = Plan::new(&space, &domains, &targets, 0, 0);
        let rows = rows(&plan);
        for t in &targets.triples {
            assert!(rows.iter().any(|r| t.held_by(r, &[])), "{t:?}");
        }
        assert!(rows.len() >= 36);
    }

    #[test]
    fn the_neighbours_step_one_dimension_of_a_sole_cover() {
        let space = Space::new("t", &[("a", 3), ("b", 4), ("c", 2)]);
        let domains = all_domains(&space);
        let targets = Targets::new(&space, &domains, false);
        let plan = Plan::new(&space, &domains, &targets, 0, 3);
        let rows = rows(&plan);
        let bound = rows.len() * space.dims.len();
        assert!(!plan.neighbours.is_empty() && plan.neighbours.len() <= bound);
        for (n, _) in &plan.neighbours {
            assert!(!rows.contains(n), "a neighbour repeats a combination");
            assert!(
                rows.iter().any(|r| {
                    let diff: Vec<usize> = (0..3).filter(|&d| r[d] != n[d]).collect();
                    diff.len() == 1 && n[diff[0]] == (r[diff[0]] + 1) % domains[diff[0]].len()
                }),
                "{n:?} is no neighbour"
            );
        }
    }

    #[test]
    fn a_focus_restricts_the_named_dimensions() {
        let space = Space::new("t", &[("a", 3), ("b", 4), ("c", 5)])
            .names("b", ["zero", "one", "two", "three"]);
        let (domains, salt) = space.focus("b=two, c=4,salt=3").expect("parses");
        assert_eq!(domains, vec![vec![0, 1, 2], vec![2], vec![4]]);
        assert_eq!(salt, 3);
        assert!(space.focus("b=t").is_err(), "`t` names two and three");
        assert!(space.focus("z=1").is_err());
        let targets = Targets::new(&space, &domains, false);
        let plan = Plan::new(&space, &domains, &targets, salt, 0);
        assert!(rows(&plan).iter().all(|r| r[1] == 2 && r[2] == 4));
        assert_eq!(rows(&plan).len(), 3);
    }

    #[test]
    fn a_value_excluded_beside_everything_is_dead() {
        let space = Space::new("t", &[("a", 2), ("b", 2)])
            .exclude(|p| (p.get(0) == Some(1)).then_some("a=1 is never exercised"));
        let targets = Targets::new(&space, &all_domains(&space), false);
        assert_eq!(targets.dead, vec![(0, 1)]);
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `stability_profile`: how a window of samples settles, at several
//! scales in one evaluation (issue #2).
//!
//! `stability` asks one question of one window. A host that needs to
//! *characterize* a signal, how variable it is at each scale, which scale
//! it first settles at, whether it is still trending, asks this node
//! instead. Each scale is a trailing window, measured in samples or in
//! milliseconds, and its statistics are taken over the raw samples or
//! over equal sub-windows (buckets) each reduced to one value.
//!
//! The node is a pure function of the window the host gives it, as
//! `stability` is: the host owns the sample buffer and appends to it, and
//! the node keeps nothing between evaluations. Every member comes from
//! one evaluation, so reading several of them sees one window.

use polydat::ast::{ConstantInputRefusal, SliceArc, Value};
use polydat::derive_support::NodeFunction;
use polydat::dsl::factory::ConstArg;

/// What a window is measured in: a count of samples, or milliseconds of
/// the samples' timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// `"elements"`: the last `S` samples.
    Elements,
    /// `"ms"`: the samples whose timestamp is in `(t_last - S, t_last]`.
    Millis,
}

impl Unit {
    /// The unit a program names, or why the name is none.
    fn parse(name: &str) -> Result<Unit, String> {
        match name {
            "elements" => Ok(Unit::Elements),
            "ms" => Ok(Unit::Millis),
            other => Err(format!(
                "unknown unit {other:?}; the units are \"elements\" and \"ms\""
            )),
        }
    }
}

/// How a bucket is reduced to one value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reducer {
    /// The mean of the bucket's samples.
    Mean,
    /// Their median, by selection.
    Median,
    /// Their sum.
    Sum,
    /// How many there are.
    Count,
    /// The least.
    Min,
    /// The greatest.
    Max,
    /// Their sum over the bucket's duration in milliseconds (`ms` only).
    Rate,
    /// The quantile at this fraction in `[0, 1]`, by selection, linear
    /// between the two nearest ranks (`pNN`, `pNN.N`).
    Quantile(f64),
}

impl Reducer {
    /// The reducer a program names, or why the name is none.
    fn parse(name: &str) -> Result<Reducer, String> {
        Ok(match name {
            "mean" => Reducer::Mean,
            "median" => Reducer::Median,
            "sum" => Reducer::Sum,
            "count" => Reducer::Count,
            "min" => Reducer::Min,
            "max" => Reducer::Max,
            "rate" => Reducer::Rate,
            other => match Self::quantile(other) {
                Some(q) => Reducer::Quantile(q),
                None => {
                    return Err(format!(
                        "unknown reducer {other:?}; the reducers are \"mean\", \"median\", \
                         \"sum\", \"count\", \"min\", \"max\", \"rate\" and a quantile \
                         \"pNN\" or \"pNN.N\" from \"p0\" to \"p100\""
                    ));
                }
            },
        })
    }

    /// `pNN` or `pNN.N`, one or two digits (or `100`) and at most one
    /// decimal, as a fraction in `[0, 1]`.
    fn quantile(name: &str) -> Option<f64> {
        let digits = name.strip_prefix('p')?;
        let (whole, tenth) = match digits.split_once('.') {
            Some((w, t)) => (w, Some(t)),
            None => (digits, None),
        };
        let whole_ok =
            !whole.is_empty() && whole.len() <= 3 && whole.bytes().all(|b| b.is_ascii_digit());
        let tenth_ok = tenth.is_none_or(|t| t.len() == 1 && t.bytes().all(|b| b.is_ascii_digit()));
        if !whole_ok || !tenth_ok {
            return None;
        }
        // In tenths of a percent, so `p99.9` is 999 / 1000, the nearest
        // `f64` to 0.999, with no rounding of a decimal parse between.
        let permille =
            whole.parse::<u64>().ok()? * 10 + tenth.map_or(Some(0), |t| t.parse().ok())?;
        (permille <= 1000).then_some(permille as f64 / 1000.0)
    }
}

/// How a bucket is reduced: by a built-in reducer, or by the function
/// `fn(vec_f64) -> f64` the program passed.
#[derive(Clone, Debug)]
enum Reduce {
    /// A built-in reducer, by its name.
    BuiltIn(Reducer),
    /// The program's function, compiled with the program.
    Function(NodeFunction),
}

/// The unit and the reducer a node was built with, read once from its
/// constants.
#[derive(Clone, Debug)]
pub struct Plan {
    unit: Unit,
    reducer: Reduce,
}

impl polydat::derive_support::PolydatSetup for Plan {}

impl Plan {
    /// The plan of `unit` and `reducer`, which the factory has checked:
    /// a built-in reducer's name, or a function.
    fn new(unit: &str, reducer: &NodeFunction) -> Plan {
        let unknown = |e: String| -> ! {
            panic!("stability_profile: {e}; the factory refuses it before the node is built")
        };
        Plan {
            unit: Unit::parse(unit).unwrap_or_else(|e| unknown(e)),
            reducer: match reducer.name() {
                Some(name) => Reduce::BuiltIn(Reducer::parse(name).unwrap_or_else(|e| unknown(e))),
                None => Reduce::Function(reducer.clone()),
            },
        }
    }
}

/// `unit`'s check, as its constraint reads it.
fn check_unit(name: &str) -> Result<(), String> {
    Unit::parse(name).map(|_| ())
}

/// `reducer`'s check, as its constraint reads it.
fn check_reducer(name: &str) -> Result<(), String> {
    Reducer::parse(name).map(|_| ())
}

/// The rules over two constants: `rate` divides by a bucket's duration,
/// which only a time window has, and the band is a finite width at
/// least 0.
fn validate(_name: &str, consts: &[ConstArg]) -> Result<(), String> {
    // The constants in order: unit, buckets, reducer, margin,
    // min_samples, floor.
    let unit = consts
        .first()
        .and_then(ConstArg::as_str)
        .unwrap_or("elements");
    let reducer = consts.get(2).and_then(ConstArg::as_str).unwrap_or("mean");
    if reducer == "rate" && unit != "ms" {
        return Err(format!(
            "reducer \"rate\" divides by a bucket's duration, so it needs unit \"ms\", \
             got unit {unit:?}"
        ));
    }
    let margin = polydat::dsl::factory::const_or(consts, 3, "margin", 0.05f64)?;
    if !margin.is_finite() || margin < 0.0 {
        return Err(format!("margin must be a finite f64 >= 0, got {margin}"));
    }
    Ok(())
}

/// The rules over the wire inputs the build knows, with the constants:
/// the scales are a non-empty ascending list above 0, a time window has
/// one timestamp per sample in order, and an element window holds at
/// least as many samples as it has buckets. Wire inputs: `samples` 0,
/// `scales` 1, `timestamps` 2.
fn constant_inputs(
    node: &StabilityProfile,
    constant: &dyn Fn(usize) -> Option<Value>,
) -> Result<(), ConstantInputRefusal> {
    let unit = node.plan.unit;
    if let Some(Value::VecU64(scales)) = constant(1) {
        if let Err(must_be) = check_scales(scales.as_slice()) {
            return Err(ConstantInputRefusal::new(1, must_be));
        }
        let buckets = node.buckets;
        if unit == Unit::Elements && buckets > 0 && scales.as_slice().iter().any(|&s| s < buckets) {
            return Err(ConstantInputRefusal::new(
                1,
                format!("at least buckets ({buckets}) at every scale when unit is \"elements\""),
            ));
        }
    }
    if unit == Unit::Millis
        && let Some(Value::VecI64(timestamps)) = constant(2)
    {
        let timestamps = timestamps.as_slice();
        if timestamps.is_empty() {
            return Err(ConstantInputRefusal::new(
                2,
                "one timestamp per sample when unit is \"ms\"",
            ));
        }
        if !in_order(timestamps) {
            return Err(ConstantInputRefusal::new(2, "in non-decreasing order"));
        }
        if let Some(Value::VecF64(samples)) = constant(0)
            && samples.len() != timestamps.len()
        {
            return Err(ConstantInputRefusal::new(
                2,
                format!(
                    "one timestamp per sample ({}) when unit is \"ms\"",
                    samples.len()
                ),
            ));
        }
    }
    Ok(())
}

/// Whether `scales` is a list a profile is taken at: what it must be
/// otherwise.
fn check_scales(scales: &[u64]) -> Result<(), &'static str> {
    if scales.is_empty() {
        return Err("a non-empty list");
    }
    if scales.contains(&0) {
        return Err("a list of scales above 0");
    }
    if scales.windows(2).any(|w| w[0] >= w[1]) {
        return Err("ascending");
    }
    Ok(())
}

/// Whether `t` never decreases.
fn in_order(t: &[i64]) -> bool {
    t.windows(2).all(|w| w[0] <= w[1])
}

/// The stability of a window of samples at several scales: per scale, the
/// level, the spread, the trend and the verdict, and the smallest scale
/// that has settled.
///
/// Signature: `stability_profile(samples: vec_f64, scales: vec_u64, unit:
/// str = "elements", timestamps: vec_i64 = [], buckets: u64 = 0, reducer:
/// str | fn(vec_f64) -> f64 = "mean", margin: f64 = 0.05, min_samples: u64
/// = 4, floor: f64 = 1.0) -> {n: vec_u64, covered: vec_u64, center: vec_f64, mean: vec_f64,
/// stddev: vec_f64, cv: vec_f64, mad_rel: vec_f64, min: vec_f64, max:
/// vec_f64, range_rel: vec_f64, slope_rel: vec_f64, drift_rel: vec_f64,
/// stable: vec_bool, settled_scale: u64, settled_value: f64}`
///
/// Every list member is aligned with `scales`: position `i` describes
/// `scales[i]`.
///
/// - **Windows.** For a scale `S`, the window is the trailing part of
///   `samples` (oldest first). With `unit = "elements"` it is the last `S`
///   samples, or all of them when there are fewer, and `covered[i] < S`
///   shows the shortfall. With `unit = "ms"` it is the samples whose
///   timestamp is in `(t_last - S, t_last]`, `t_last` the newest;
///   `timestamps` holds one per sample, in non-decreasing order.
/// - **Buckets.** With `buckets = B > 0`, each window is split into `B`
///   equal sub-windows, by sample count or by time, and each is reduced
///   to one value by `reducer`; the statistics are taken over those
///   values. An empty bucket is skipped, so `n[i]` is how many carried
///   data. With `B = 0` they are taken over the raw samples, and `n[i] =
///   covered[i]`. The built-in reducers are `mean`, `median`, `sum`,
///   `count`, `min`, `max`, `rate` (the sum over the bucket's duration in
///   milliseconds, `ms` only), and the quantiles `pNN` and `pNN.N`
///   (`p50`, `p99.9`), linear between the two nearest ranks. `reducer`
///   also takes a function `fn(vec_f64) -> f64` (module_system.md §8): a
///   module or a library node by name, or a partial application, which
///   reduces each bucket's samples; a bucket it answers `None` for is
///   skipped, as an empty one is.
/// - **Statistics.** Over the values `v` of a scale: `center` is their
///   median, `mean`, `stddev` (population), `min` and `max`; with `d =
///   max(|center|, floor)`, `cv = stddev / d`, `mad_rel` the median
///   absolute deviation from `center` over `d`, `range_rel = (max - min) /
///   d`, `slope_rel` the least-squares slope per sample or per
///   millisecond (a bucket at its midpoint) over `d`, and `drift_rel` the
///   mean of the last `⌊n/2⌋` values less the mean of the first `⌊n/2⌋`,
///   over `d`. One value has no slope and no drift: both are 0.
/// - **Verdict.** `stable[i]` is `true` when `n[i] >= min_samples`,
///   `cv[i] <= margin` and `|drift_rel[i]| <= margin` (each tested as a
///   spread within `margin · d`, as `stability` tests it), and `false`
///   otherwise. The
///   drift term keeps a slow ramp from passing on low dispersion alone.
///   `settled_scale` is the smallest stable scale and `settled_value` its
///   `center`; both are `None` when no scale is stable.
///
/// With one scale equal to the number of samples, no buckets and the
/// drift ignored, `center` is `stability`'s `level` and the `cv` test is
/// its `stable`.
///
/// A constant argument that has no answer is refused when the program is
/// built: an unknown `unit` or `reducer`, `rate` with `elements`, a
/// `margin` below 0, `min_samples` below 2, a `floor` that is not
/// positive, `scales` that are empty, not ascending, or not above 0, an
/// element scale below `buckets`, and with `ms` timestamps that are
/// missing, out of order, or not one per sample. A computed argument with
/// no answer makes every member `None`, as an empty window does.
///
/// The cost is linear in the window's length per scale, per evaluation:
/// the median, the MAD and the quantiles are by selection, not sorting,
/// in one working buffer. A kernel state keeps that buffer, and on a
/// compiled engine the lists the node answers, in storage of its own,
/// rewritten in place by each evaluation: past the first, an
/// evaluation with a built-in reducer allocates nothing on a compiled
/// engine, and on the interpreter only the lists it hands on.
#[polydat::polydat_node(
    category = Math,
    validate = validate,
    constant_inputs = constant_inputs,
    compiled_slot = compiled_slot,
    compiled_members = compiled_members,
    state = profile_state,
    output_names(
        n,
        covered,
        center,
        mean,
        stddev,
        cv,
        mad_rel,
        min,
        max,
        range_rel,
        slope_rel,
        drift_rel,
        stable,
        settled_scale,
        settled_value
    )
)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn stability_profile(
    samples: &[f64],
    scales: &[u64],
    #[poly_default("elements")]
    #[constraint(StrParser(check_unit))]
    unit: polydat::derive_support::Const<&str>,
    #[poly_default([])] timestamps: &[i64],
    #[poly_default(0u64)] buckets: polydat::derive_support::Const<u64>,
    #[poly_default("mean")]
    #[constraint(StrParser(check_reducer))]
    #[poly_function("fn(vec_f64) -> f64")]
    reducer: polydat::derive_support::Const<&NodeFunction>,
    #[poly_default(0.05f64)] margin: polydat::derive_support::Const<f64>,
    #[poly_default(4u64)]
    #[constraint(MinU64(2))]
    min_samples: polydat::derive_support::Const<u64>,
    #[poly_default(1.0f64)]
    #[constraint(PositiveFiniteF64)]
    floor: polydat::derive_support::Const<f64>,
    #[poly_const(Plan::new, from = (unit, reducer))] plan: &Plan,
) -> Option<(
    Vec<u64>,
    Vec<u64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
    Option<u64>,
    Option<f64>,
)> {
    let _ = (unit, reducer);
    let settings = Settings {
        plan,
        buckets: *buckets,
        margin: *margin,
        min_samples: *min_samples,
        floor: *floor,
    };
    let mut p = Profile::default();
    let settled = profile(
        samples,
        scales,
        timestamps,
        &settings,
        &mut Work::default(),
        p.lists(),
    )?;
    Some((
        p.n,
        p.covered,
        p.center,
        p.mean,
        p.stddev,
        p.cv,
        p.mad_rel,
        p.min,
        p.max,
        p.range_rel,
        p.slope_rel,
        p.drift_rel,
        p.stable,
        settled.scale,
        settled.value,
    ))
}

/// The constants a profile is taken under.
#[derive(Clone, Copy, Debug)]
struct Settings<'a> {
    plan: &'a Plan,
    buckets: u64,
    margin: f64,
    min_samples: u64,
    floor: f64,
}

impl Settings<'_> {
    /// The constants `node` was built with, borrowed from it.
    fn of(node: &StabilityProfile) -> Settings<'_> {
        Settings {
            plan: &node.plan,
            buckets: node.buckets,
            margin: node.margin,
            min_samples: node.min_samples,
            floor: node.floor,
        }
    }
}

/// The constants of a node, owned, for a kit to keep.
#[derive(Clone, Debug)]
struct OwnedSettings {
    plan: Plan,
    buckets: u64,
    margin: f64,
    min_samples: u64,
    floor: f64,
}

impl OwnedSettings {
    /// The constants `node` was built with.
    fn of(node: &StabilityProfile) -> OwnedSettings {
        let s = Settings::of(node);
        OwnedSettings {
            plan: s.plan.clone(),
            buckets: s.buckets,
            margin: s.margin,
            min_samples: s.min_samples,
            floor: s.floor,
        }
    }

    /// The same constants, borrowed.
    fn settings(&self) -> Settings<'_> {
        Settings {
            plan: &self.plan,
            buckets: self.buckets,
            margin: self.margin,
            min_samples: self.min_samples,
            floor: self.floor,
        }
    }
}

/// A profile's lists, one entry per scale in each, owned: what the
/// plain evaluation answers, and what the interpreter's state keeps
/// between evaluations.
#[derive(Debug, Default, PartialEq)]
struct Profile {
    n: Vec<u64>,
    covered: Vec<u64>,
    center: Vec<f64>,
    mean: Vec<f64>,
    stddev: Vec<f64>,
    cv: Vec<f64>,
    mad_rel: Vec<f64>,
    min: Vec<f64>,
    max: Vec<f64>,
    range_rel: Vec<f64>,
    slope_rel: Vec<f64>,
    drift_rel: Vec<f64>,
    stable: Vec<bool>,
}

impl Profile {
    /// The lists, to be written.
    fn lists(&mut self) -> Lists<'_> {
        Lists {
            n: &mut self.n,
            covered: &mut self.covered,
            center: &mut self.center,
            mean: &mut self.mean,
            stddev: &mut self.stddev,
            cv: &mut self.cv,
            mad_rel: &mut self.mad_rel,
            min: &mut self.min,
            max: &mut self.max,
            range_rel: &mut self.range_rel,
            slope_rel: &mut self.slope_rel,
            drift_rel: &mut self.drift_rel,
            stable: &mut self.stable,
        }
    }
}

/// Where a profile's lists are written: a [`Profile`]'s, or the scratch
/// entries a compiled step publishes them from. [`profile`] clears each
/// and appends one entry per scale, so each buffer's allocation is
/// reused from one evaluation to the next.
struct Lists<'a> {
    n: &'a mut Vec<u64>,
    covered: &'a mut Vec<u64>,
    center: &'a mut Vec<f64>,
    mean: &'a mut Vec<f64>,
    stddev: &'a mut Vec<f64>,
    cv: &'a mut Vec<f64>,
    mad_rel: &'a mut Vec<f64>,
    min: &'a mut Vec<f64>,
    max: &'a mut Vec<f64>,
    range_rel: &'a mut Vec<f64>,
    slope_rel: &'a mut Vec<f64>,
    drift_rel: &'a mut Vec<f64>,
    stable: &'a mut Vec<bool>,
}

impl Lists<'_> {
    /// Every list emptied, its allocation kept.
    fn clear(&mut self) {
        self.n.clear();
        self.covered.clear();
        for v in [
            &mut *self.center,
            &mut *self.mean,
            &mut *self.stddev,
            &mut *self.cv,
            &mut *self.mad_rel,
            &mut *self.min,
            &mut *self.max,
            &mut *self.range_rel,
            &mut *self.slope_rel,
            &mut *self.drift_rel,
        ] {
            v.clear();
        }
        self.stable.clear();
    }
}

/// The smallest stable scale and its center, both `None` when no scale
/// is stable.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settled {
    scale: Option<u64>,
    value: Option<f64>,
}

/// The working buffers a profile is computed in, which a kernel state
/// keeps in its `State` entry across evaluations (in a [`Memo`]).
#[derive(Debug, Default)]
struct Work {
    /// One scale's values: its samples, or its buckets' reductions.
    values: Vec<f64>,
    /// Their positions.
    xs: Vec<f64>,
    /// The one buffer every selection runs in: a bucket's quantile, the
    /// center, and the deviations the MAD is taken over.
    scratch: Vec<f64>,
}

/// A kernel state's storage for the node, in its `State` entry: the
/// working buffers and the lists last computed, which the interpreter
/// answers from and a compiled step copies into the entries it
/// publishes.
#[derive(Debug, Default)]
struct Memo {
    work: Work,
    profile: Profile,
}

/// The node's evaluation in a kernel state's own storage
/// (`PolydatNode::eval_in`): one `State` entry, holding a [`Memo`].
pub(crate) mod profile_state {
    use super::{Memo, Settings, StabilityProfile, profile};
    use polydat::ast::{PolydatNode, ScratchBuf, ScratchElem, SliceArc, Value};

    pub(crate) fn layout(_node: &StabilityProfile) -> Vec<ScratchElem> {
        vec![ScratchElem::State]
    }

    pub(crate) fn eval(
        node: &StabilityProfile,
        scratch: &mut [ScratchBuf],
        inputs: &[Value],
        outputs: &mut [Value],
    ) {
        let (
            [
                Value::VecF64(samples),
                Value::VecU64(scales),
                Value::VecI64(timestamps),
            ],
            [ScratchBuf::State(state)],
        ) = (inputs, scratch)
        else {
            // Inputs carried otherwise, or a state laid out otherwise:
            // the plain evaluation, which reads any form of them.
            return node.eval(inputs, outputs);
        };
        let Memo { work, profile: p } = state.get_or_insert_with(Memo::default);
        let settled = profile(
            samples.as_slice(),
            scales.as_slice(),
            timestamps.as_slice(),
            &Settings::of(node),
            work,
            p.lists(),
        );
        let Some(settled) = settled else {
            outputs.fill(Value::None);
            return;
        };
        outputs[0] = Value::VecU64(SliceArc::from_slice(&p.n));
        outputs[1] = Value::VecU64(SliceArc::from_slice(&p.covered));
        let lists = [
            &p.center,
            &p.mean,
            &p.stddev,
            &p.cv,
            &p.mad_rel,
            &p.min,
            &p.max,
            &p.range_rel,
            &p.slope_rel,
            &p.drift_rel,
        ];
        for (out, list) in outputs[2..12].iter_mut().zip(lists) {
            *out = Value::VecF64(SliceArc::from_slice(list));
        }
        outputs[12] = Value::VecBool(SliceArc::from_slice(&p.stable));
        outputs[13] = settled.scale.map_or(Value::None, Value::U64);
        outputs[14] = settled.value.map_or(Value::None, Value::F64);
    }
}

/// The scratch entries of the node's kits: its working buffers, then
/// one entry per list output in port order, each the storage the step
/// publishes that list from.
fn kit_scratch() -> Vec<polydat::ast::ScratchElem> {
    use polydat::ast::ScratchElem::{Bool, F64, State, U64};
    vec![
        State, U64, U64, F64, F64, F64, F64, F64, F64, F64, F64, F64, F64, Bool,
    ]
}

/// One input's `(ptr, len)` pair as the slice it names.
///
/// # Safety
///
/// The pair was published by its producer into storage alive until
/// that producer reruns (compiled_handles.md, axioms S3 and S4), and
/// its wire is a list of `T`.
unsafe fn pair_slice<T>(pair: &[u64]) -> &[T] {
    let (ptr, len) = (pair[0] as usize, pair[1] as usize);
    if len == 0 {
        &[]
    } else {
        // SAFETY: as the function states.
        unsafe { std::slice::from_raw_parts(ptr as *const T, len) }
    }
}

/// A vector's pair, as a step publishes it.
fn pair_of<T>(v: &[T]) -> (u64, u64) {
    (v.as_ptr() as usize as u64, v.len() as u64)
}

/// The profile of the window in `inputs` (`samples`, `scales` and
/// `timestamps`, a pair each), written into the kit's own `scratch`
/// entries ([`kit_scratch`]) with every list's pair published into
/// `outputs`, then `settled_scale` and `settled_value`; `None` when the
/// inputs have no answer, having written no entry and no slot.
fn run_kit(
    settings: &Settings<'_>,
    inputs: &[u64],
    outputs: &mut [u64],
    scratch: &mut [polydat::ast::ScratchBuf],
) -> Option<Settled> {
    use polydat::ast::ScratchBuf;
    // SAFETY: each pair is a list wire of the port's element type,
    // published by its producer (axioms S3, S4).
    let (samples, scales, timestamps) = unsafe {
        (
            pair_slice::<f64>(&inputs[0..2]),
            pair_slice::<u64>(&inputs[2..4]),
            pair_slice::<i64>(&inputs[4..6]),
        )
    };
    let [
        ScratchBuf::State(state),
        ScratchBuf::U64(n),
        ScratchBuf::U64(covered),
        ScratchBuf::F64(center),
        ScratchBuf::F64(mean),
        ScratchBuf::F64(stddev),
        ScratchBuf::F64(cv),
        ScratchBuf::F64(mad_rel),
        ScratchBuf::F64(min),
        ScratchBuf::F64(max),
        ScratchBuf::F64(range_rel),
        ScratchBuf::F64(slope_rel),
        ScratchBuf::F64(drift_rel),
        ScratchBuf::Bool(stable),
    ] = scratch
    else {
        unreachable!("stability_profile: the step's scratch is the kit's layout");
    };
    // Computed in the state's own lists and copied into the published
    // entries only on an answer: an answer of `None` leaves every
    // published list, and so every pair in the slots, as it was.
    let Memo { work, profile: p } = state.get_or_insert_with(Memo::default);
    let settled = profile(samples, scales, timestamps, settings, work, p.lists())?;
    for (to, from) in [(&mut *n, &p.n), (&mut *covered, &p.covered)] {
        to.clear();
        to.extend_from_slice(from);
    }
    for (to, from) in [
        (&mut *center, &p.center),
        (&mut *mean, &p.mean),
        (&mut *stddev, &p.stddev),
        (&mut *cv, &p.cv),
        (&mut *mad_rel, &p.mad_rel),
        (&mut *min, &p.min),
        (&mut *max, &p.max),
        (&mut *range_rel, &p.range_rel),
        (&mut *slope_rel, &p.slope_rel),
        (&mut *drift_rel, &p.drift_rel),
    ] {
        to.clear();
        to.extend_from_slice(from);
    }
    stable.clear();
    stable.extend_from_slice(&p.stable);
    let pairs = [
        pair_of(n),
        pair_of(covered),
        pair_of(center),
        pair_of(mean),
        pair_of(stddev),
        pair_of(cv),
        pair_of(mad_rel),
        pair_of(min),
        pair_of(max),
        pair_of(range_rel),
        pair_of(slope_rel),
        pair_of(drift_rel),
        pair_of(stable),
    ];
    for (k, (ptr, len)) in pairs.into_iter().enumerate() {
        outputs[2 * k] = ptr;
        outputs[2 * k + 1] = len;
    }
    if let Some(scale) = settled.scale {
        outputs[26] = scale;
    }
    if let Some(value) = settled.value {
        outputs[27] = value.to_bits();
    }
    Some(settled)
}

/// The node's slot kit, whose scratch layout every compiled step lays
/// the node's entries out by: it keeps no `None`, so an answer of
/// `None`, on every output or on the settled members alone, fails by
/// the node's name. No engine runs it where it can run
/// [`compiled_members`]: every engine that keeps `None` runs that kit
/// in the step's typed evaluation, and pure native runs it wrapped, so a
/// settled member's `None` reaches `has_value` and `default_or` and
/// fails only where another step or a host reads it (engines.md §3.3).
fn compiled_slot(
    node: &StabilityProfile,
    _wire_types: &[polydat::ast::PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledSlotKit {
    let owned = OwnedSettings::of(node);
    polydat::ast::CompiledSlotKit::new(kit_scratch(), move |inputs, outputs, scratch| {
        let Some(settled) = run_kit(&owned.settings(), inputs, outputs, scratch) else {
            panic!(
                "stability_profile answered None on its outputs, and this compiled slot does \
                 not carry a `None`: run this program on an engine that keeps `None` \
                 (docs/design/engines.md §3.3)"
            );
        };
        if settled.scale.is_none() || settled.value.is_none() {
            panic!(
                "stability_profile answered None on one of its outputs, and a compiled slot \
                 cannot carry a `None` for one output alone: run this program on an engine \
                 that keeps `None` (docs/design/engines.md §3.3)"
            );
        }
    })
}

/// The node's kit that answers `None` output by output
/// (`PolydatNode::compiled_slot_members`): the settled members alone
/// when no scale is stable, every output when the inputs have no
/// answer. A compiled step runs it in place of the typed evaluation,
/// over the scratch entries of [`compiled_slot`].
fn compiled_members(
    node: &StabilityProfile,
    _wire_types: &[polydat::ast::PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledMembersKit {
    let owned = OwnedSettings::of(node);
    polydat::ast::CompiledMembersKit::new(kit_scratch(), move |inputs, outputs, scratch, none| {
        match run_kit(&owned.settings(), inputs, outputs, scratch) {
            None => none.fill(true),
            Some(settled) => {
                none[13] = settled.scale.is_none();
                none[14] = settled.value.is_none();
            }
        }
    })
}

/// The profile of `samples` at `scales`, written into `out` with
/// `work` for its working storage, and its settled scale; `None` when
/// the inputs have no answer: no samples, scales that are empty, not
/// ascending or not above 0, an element scale below the bucket count,
/// or with `ms` timestamps that are not one per sample in order.
fn profile(
    samples: &[f64],
    scales: &[u64],
    timestamps: &[i64],
    s: &Settings<'_>,
    work: &mut Work,
    mut out: Lists<'_>,
) -> Option<Settled> {
    out.clear();
    if samples.is_empty() || check_scales(scales).is_err() {
        return None;
    }
    let unit = s.plan.unit;
    if unit == Unit::Millis && (timestamps.len() != samples.len() || !in_order(timestamps)) {
        return None;
    }
    if unit == Unit::Elements && s.buckets > 0 && scales.iter().any(|&sc| sc < s.buckets) {
        return None;
    }
    let mut settled = Settled {
        scale: None,
        value: None,
    };
    let Work {
        values,
        xs,
        scratch,
    } = work;
    for &scale in scales {
        let (start, x_of) = match unit {
            Unit::Elements => {
                let c = usize::try_from(scale).map_or(samples.len(), |c| c.min(samples.len()));
                (samples.len() - c, None)
            }
            Unit::Millis => {
                let t_last = timestamps[timestamps.len() - 1];
                let from = i128::from(t_last) - i128::from(scale);
                let start = timestamps.partition_point(|&t| i128::from(t) <= from);
                (start, Some(from))
            }
        };
        let window = &samples[start..];
        let covered = window.len();
        values.clear();
        xs.clear();
        if s.buckets == 0 {
            values.extend_from_slice(window);
            match x_of {
                None => xs.extend((0..covered).map(|i| i as f64)),
                Some(_) => xs.extend(timestamps[start..].iter().map(|&t| t as f64)),
            }
        } else {
            let b = s.buckets as usize;
            match x_of {
                None => {
                    // `b` equal runs of the window's samples.
                    for k in 0..b {
                        let lo = k * covered / b;
                        let hi = (k + 1) * covered / b;
                        if lo < hi
                            && let Some(v) = reduce(&window[lo..hi], &s.plan.reducer, 0.0, scratch)
                        {
                            values.push(v);
                            xs.push((lo + hi) as f64 / 2.0);
                        }
                    }
                }
                Some(from) => {
                    // `b` equal spans of `(from, t_last]`: a timestamp
                    // `t` is in span `ceil((t - from) · b / S) - 1`.
                    let span = scale as f64 / b as f64;
                    let ts = &timestamps[start..];
                    let mut lo = 0usize;
                    while lo < covered {
                        let k = bucket_of(ts[lo], from, scale, b);
                        let mut hi = lo + 1;
                        while hi < covered && bucket_of(ts[hi], from, scale, b) == k {
                            hi += 1;
                        }
                        if let Some(v) = reduce(&window[lo..hi], &s.plan.reducer, span, scratch) {
                            values.push(v);
                            xs.push(from as f64 + (k as f64 + 0.5) * span);
                        }
                        lo = hi;
                    }
                }
            }
        }
        if values.is_empty() {
            // Every bucket was skipped: the function answered none.
            return None;
        }
        let st = statistics(values, xs, s.floor, scratch);
        let n = values.len();
        let band = s.margin * st.floor;
        let stable =
            n as u64 >= s.min_samples && st.stddev <= band && (st.drift * st.floor).abs() <= band;
        if stable && settled.scale.is_none() {
            settled = Settled {
                scale: Some(scale),
                value: Some(st.center),
            };
        }
        out.n.push(n as u64);
        out.covered.push(covered as u64);
        out.center.push(st.center);
        out.mean.push(st.mean);
        out.stddev.push(st.stddev);
        out.cv.push(st.stddev / st.floor);
        out.mad_rel.push(st.mad / st.floor);
        out.min.push(st.min);
        out.max.push(st.max);
        out.range_rel.push((st.max - st.min) / st.floor);
        out.slope_rel.push(st.slope / st.floor);
        out.drift_rel.push(st.drift);
        out.stable.push(stable);
    }
    Some(settled)
}

/// The span of `(from, from + scale]` that `t` is in, of `b` equal ones.
fn bucket_of(t: i64, from: i128, scale: u64, b: usize) -> usize {
    let offset = i128::from(t) - from;
    let k = (offset * b as i128 + i128::from(scale) - 1) / i128::from(scale) - 1;
    (k.max(0) as usize).min(b - 1)
}

/// One bucket reduced by `reducer`; `span` is its duration in
/// milliseconds, which `rate` divides by. `None` where the program's
/// function answers none for it.
fn reduce(bucket: &[f64], reducer: &Reduce, span: f64, scratch: &mut Vec<f64>) -> Option<f64> {
    match reducer {
        Reduce::BuiltIn(r) => Some(built_in(bucket, *r, span, scratch)),
        Reduce::Function(f) => {
            let fun = f.function().expect("a function reducer holds its function");
            match fun.call(&[Value::VecF64(SliceArc::from_slice(bucket))]) {
                Value::F64(v) => Some(v),
                Value::None => None,
                other => panic!(
                    "stability_profile: the reducer {} answered {}, not an f64",
                    fun.label(),
                    other.type_name()
                ),
            }
        }
    }
}

/// One bucket reduced by the built-in `reducer`.
fn built_in(bucket: &[f64], reducer: Reducer, span: f64, scratch: &mut Vec<f64>) -> f64 {
    let sum = || bucket.iter().sum::<f64>();
    match reducer {
        Reducer::Mean => sum() / bucket.len() as f64,
        Reducer::Median => quantile(bucket, 0.5, scratch),
        Reducer::Sum => sum(),
        Reducer::Count => bucket.len() as f64,
        Reducer::Min => bucket.iter().copied().fold(f64::INFINITY, f64::min),
        Reducer::Max => bucket.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        Reducer::Rate => sum() / span,
        Reducer::Quantile(q) => quantile(bucket, q, scratch),
    }
}

/// The quantile at `q` of a non-empty `v`, linear between the two
/// nearest ranks, by selection in `scratch`: linear in `v`'s length.
/// The median is `q = 0.5`, the mean of the two middle values of an
/// even count.
fn quantile(v: &[f64], q: f64, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend_from_slice(v);
    quantile_in_place(scratch, q)
}

/// [`quantile`] of the non-empty `v` itself, which the selection
/// reorders. The answer depends on `v`'s values alone, not their order.
fn quantile_in_place(v: &mut [f64], q: f64) -> f64 {
    let h = q * (v.len() - 1) as f64;
    let lo = h.floor() as usize;
    let frac = h - lo as f64;
    let (_, at, above) = v.select_nth_unstable_by(lo, f64::total_cmp);
    let at = *at;
    if frac == 0.0 || above.is_empty() {
        return at;
    }
    let next = above.iter().copied().fold(f64::INFINITY, f64::min);
    at + frac * (next - at)
}

/// The statistics of one scale's values.
struct Stats {
    center: f64,
    mean: f64,
    stddev: f64,
    min: f64,
    max: f64,
    mad: f64,
    slope: f64,
    /// Already over `floor`.
    drift: f64,
    /// `max(|center|, floor)`, what the relative figures divide by.
    floor: f64,
}

/// The statistics of a non-empty `v`, whose positions are `x`; the
/// selections run in `scratch`.
fn statistics(v: &[f64], x: &[f64], floor: f64, scratch: &mut Vec<f64>) -> Stats {
    let n = v.len();
    let center = quantile(v, 0.5, scratch);
    let mean = v.iter().sum::<f64>() / n as f64;
    let var = v
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let min = v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // The deviations from the center, in the same buffer the center
    // was selected in.
    scratch.clear();
    scratch.extend(v.iter().map(|x| (x - center).abs()));
    let mad = quantile_in_place(scratch, 0.5);
    let x_mean = x.iter().sum::<f64>() / n as f64;
    let (sxy, sxx) = x.iter().zip(v).fold((0.0, 0.0), |(sxy, sxx), (xi, vi)| {
        let dx = xi - x_mean;
        (sxy + dx * (vi - mean), sxx + dx * dx)
    });
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let d = center.abs().max(floor);
    let half = n / 2;
    let drift = if half == 0 {
        0.0
    } else {
        let first = v[..half].iter().sum::<f64>() / half as f64;
        let last = v[n - half..].iter().sum::<f64>() / half as f64;
        (last - first) / d
    };
    Stats {
        center,
        mean,
        stddev: var.sqrt(),
        min,
        max,
        mad,
        slope,
        drift,
        floor: d,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::ScratchBuf;

    fn settings(unit: Unit, buckets: u64, reducer: Reducer) -> OwnedSettings {
        OwnedSettings {
            plan: Plan {
                unit,
                reducer: Reduce::BuiltIn(reducer),
            },
            buckets,
            margin: 0.05,
            min_samples: 4,
            floor: 1.0,
        }
    }

    /// The quantiles are linear between the two nearest ranks, so the
    /// median of an even count is the mean of its middle values.
    #[test]
    fn quantiles_by_selection() {
        let mut s = Vec::new();
        let v = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(quantile(&v, 0.5, &mut s), 2.5);
        assert_eq!(quantile(&v, 0.0, &mut s), 1.0);
        assert_eq!(quantile(&v, 1.0, &mut s), 4.0);
        assert!((quantile(&v, 0.99, &mut s) - 3.97).abs() < 1e-12);
        assert_eq!(quantile(&[7.0], 0.3, &mut s), 7.0);
    }

    /// The reducer names, the quantile forms among them.
    #[test]
    fn reducer_names() {
        assert_eq!(Reducer::parse("p50"), Ok(Reducer::Quantile(0.5)));
        assert_eq!(Reducer::parse("p99.9"), Ok(Reducer::Quantile(0.999)));
        assert_eq!(Reducer::parse("p100"), Ok(Reducer::Quantile(1.0)));
        assert_eq!(Reducer::parse("p0"), Ok(Reducer::Quantile(0.0)));
        for bad in ["p", "p101", "p9.99", "p-1", "p1e1", "avg", "p.5", "p50."] {
            assert!(Reducer::parse(bad).is_err(), "{bad}");
        }
    }

    /// A time bucket is a span of `(from, from + S]`, its last instant
    /// inside it.
    #[test]
    fn time_buckets_close_on_the_right() {
        // (0, 10] in 2 spans: (0, 5] and (5, 10].
        assert_eq!(bucket_of(1, 0, 10, 2), 0);
        assert_eq!(bucket_of(5, 0, 10, 2), 0);
        assert_eq!(bucket_of(6, 0, 10, 2), 1);
        assert_eq!(bucket_of(10, 0, 10, 2), 1);
    }

    /// A steady window settles at its smallest scale.
    #[test]
    fn steady_settles_at_the_smallest_scale() {
        let mut p = Profile::default();
        let settled = profile(
            &[5.0; 40],
            &[4, 8, 40],
            &[],
            &settings(Unit::Elements, 0, Reducer::Mean).settings(),
            &mut Work::default(),
            p.lists(),
        )
        .expect("a profile");
        assert_eq!(p.stable, vec![true, true, true]);
        assert_eq!(
            settled,
            Settled {
                scale: Some(4),
                value: Some(5.0)
            }
        );
        assert_eq!(p.covered, vec![4, 8, 40]);
    }

    /// The kit writes the profile into its own scratch entries, the
    /// lists a fresh evaluation answers, and a second evaluation over
    /// a window of the same shape rewrites them in the allocations the
    /// first made: what a compiled step publishes stays where it was.
    #[test]
    fn the_kit_rewrites_its_lists_in_place() {
        let owned = settings(Unit::Elements, 4, Reducer::Quantile(0.9));
        let s = owned.settings();
        let mut scratch: Vec<ScratchBuf> = kit_scratch().into_iter().map(ScratchBuf::new).collect();
        let scales = [8u64, 16, 32];
        let mut outputs = [0u64; 28];
        let mut published: Option<Vec<u64>> = None;
        for k in [1.0f64, 1.03] {
            let samples: Vec<f64> = (0..32).map(|i| (10.0 + (i % 5) as f64 * 0.1) * k).collect();
            let inputs = [
                samples.as_ptr() as usize as u64,
                samples.len() as u64,
                scales.as_ptr() as usize as u64,
                scales.len() as u64,
                1,
                0,
            ];
            let settled = run_kit(&s, &inputs, &mut outputs, &mut scratch).expect("an answer");
            let mut want = Profile::default();
            let want_settled = profile(
                &samples,
                &scales,
                &[],
                &s,
                &mut Work::default(),
                want.lists(),
            )
            .expect("an answer");
            assert_eq!(settled, want_settled);
            let ScratchBuf::F64(center) = &scratch[3] else {
                panic!("the center's entry")
            };
            assert_eq!(center, &want.center);
            let ScratchBuf::Bool(stable) = &scratch[13] else {
                panic!("the verdict's entry")
            };
            assert_eq!(stable, &want.stable);
            // Every list's pair is its entry's.
            for (k, entry) in scratch[1..].iter().enumerate() {
                assert_eq!((outputs[2 * k], outputs[2 * k + 1]), entry.ptr_len());
            }
            let pairs = outputs[..26].to_vec();
            if let Some(first) = &published {
                assert_eq!(first, &pairs, "the lists moved between evaluations");
            }
            published = Some(pairs);
        }
    }

    /// A window with no answer publishes nothing and says so; one where
    /// no scale is stable answers every list and no settled scale.
    #[test]
    fn the_kit_says_which_members_are_none() {
        let owned = settings(Unit::Elements, 0, Reducer::Mean);
        let s = owned.settings();
        let mut scratch: Vec<ScratchBuf> = kit_scratch().into_iter().map(ScratchBuf::new).collect();
        let mut outputs = [0u64; 28];
        let scales = [4u64, 8];
        let ramp: Vec<f64> = (0..8).map(|i| i as f64 * 10.0).collect();
        let inputs = [
            ramp.as_ptr() as usize as u64,
            8,
            scales.as_ptr() as usize as u64,
            2,
            1,
            0,
        ];
        let settled = run_kit(&s, &inputs, &mut outputs, &mut scratch).expect("an answer");
        assert_eq!(
            settled,
            Settled {
                scale: None,
                value: None
            }
        );
        let empty = [1, 0, scales.as_ptr() as usize as u64, 2, 1, 0];
        assert_eq!(run_kit(&s, &empty, &mut outputs, &mut scratch), None);
    }
}

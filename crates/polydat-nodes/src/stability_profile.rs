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
/// the median, the MAD and the quantiles are by selection, not sorting.
#[polydat::polydat_node(
    category = Math,
    validate = validate,
    constant_inputs = constant_inputs,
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
        plan: plan.clone(),
        buckets: *buckets,
        margin: *margin,
        min_samples: *min_samples,
        floor: *floor,
    };
    let p = profile(samples, scales, timestamps, &settings)?;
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
        p.settled_scale,
        p.settled_value,
    ))
}

/// The constants a profile is taken under.
#[derive(Clone, Debug)]
struct Settings {
    plan: Plan,
    buckets: u64,
    margin: f64,
    min_samples: u64,
    floor: f64,
}

/// A profile: one entry per scale in each list.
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
    settled_scale: Option<u64>,
    settled_value: Option<f64>,
}

/// The profile of `samples` at `scales`, or `None` when the inputs have
/// no answer: no samples, scales that are empty, not ascending or not
/// above 0, an element scale below the bucket count, or with `ms`
/// timestamps that are not one per sample in order.
fn profile(samples: &[f64], scales: &[u64], timestamps: &[i64], s: &Settings) -> Option<Profile> {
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
    let mut out = Profile::default();
    // Working storage, reused across scales.
    let mut values: Vec<f64> = Vec::new();
    let mut xs: Vec<f64> = Vec::new();
    let mut scratch: Vec<f64> = Vec::new();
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
                            && let Some(v) =
                                reduce(&window[lo..hi], &s.plan.reducer, 0.0, &mut scratch)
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
                        if let Some(v) =
                            reduce(&window[lo..hi], &s.plan.reducer, span, &mut scratch)
                        {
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
        let st = statistics(&values, &xs, s.floor, &mut scratch);
        let n = values.len();
        let band = s.margin * st.floor;
        let stable =
            n as u64 >= s.min_samples && st.stddev <= band && (st.drift * st.floor).abs() <= band;
        if stable && out.settled_scale.is_none() {
            out.settled_scale = Some(scale);
            out.settled_value = Some(st.center);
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
    Some(out)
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
            match fun.call(&[Value::VecF64(SliceArc::from_vec(bucket.to_vec()))]) {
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
/// nearest ranks, by selection: linear in `v`'s length. The median is
/// `q = 0.5`, the mean of the two middle values of an even count.
fn quantile(v: &[f64], q: f64, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend_from_slice(v);
    let h = q * (scratch.len() - 1) as f64;
    let lo = h.floor() as usize;
    let frac = h - lo as f64;
    let (_, at, above) = scratch.select_nth_unstable_by(lo, f64::total_cmp);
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

/// The statistics of a non-empty `v`, whose positions are `x`.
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
    let deviations: Vec<f64> = v.iter().map(|x| (x - center).abs()).collect();
    let mad = quantile(&deviations, 0.5, scratch);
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

    fn settings(unit: Unit, buckets: u64, reducer: Reducer) -> Settings {
        Settings {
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
        let p = profile(
            &[5.0; 40],
            &[4, 8, 40],
            &[],
            &settings(Unit::Elements, 0, Reducer::Mean),
        )
        .expect("a profile");
        assert_eq!(p.stable, vec![true, true, true]);
        assert_eq!(p.settled_scale, Some(4));
        assert_eq!(p.settled_value, Some(5.0));
        assert_eq!(p.covered, vec![4, 8, 40]);
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Cardinality classes (comprehension_forms.md §6.1).
//!
//! Six classes describe every comprehension's dispense count.
//! Three are discrete (`Bounded`, `BoundedAtMost`, `Unbounded`);
//! two are continuous-domain (`Continuous`, `ContinuousAtMost`);
//! one is hybrid (`Hybrid`). The class propagates through every
//! constructor by §6.1's table.

use serde::{Deserialize, Serialize};

/// Cardinality of a comprehension's dispense stream.
///
/// Six variants (comprehension_forms.md §6.1):
///
/// - **Discrete classes** enumerate distinct tuples; the count
///   may be known exactly (`Bounded`), bounded above
///   (`BoundedAtMost`), or unknown (`Unbounded`).
/// - **Continuous classes** describe a measure-theoretic value
///   space; they cannot enumerate and must be sampled via an
///   enclosing `order(_, strategy, Some(n))` per V8.
/// - **Hybrid** is a cartesian whose children mix discrete and
///   continuous axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CardinalityClass {
    /// Discrete, exactly `n` tuples.
    Bounded(u64),

    /// Discrete, between 0 and `n` tuples (post-filter).
    BoundedAtMost(u64),

    /// Discrete, no known upper bound (generator, live stream).
    Unbounded,

    /// Continuous source — bounded or unbounded real intervals
    /// with an integrable product measure. Sampled rather than
    /// enumerated; V8 requires an enclosing
    /// `order(_, strategy, Some(n))` before reaching a
    /// `PolyStreamer`.
    Continuous {
        /// The interval of each axis.
        intervals: Vec<Interval>,
        /// The measure sampled.
        measure: ProductMeasure,
    },

    /// Filtered continuous source. Measure reduced by the
    /// predicate; still requires sampling.
    ContinuousAtMost {
        /// The interval of each axis.
        intervals: Vec<Interval>,
        /// The measure before the predicate reduces it.
        measure_at_most: ProductMeasure,
    },

    /// Mixed discrete × continuous cartesian. The discrete part
    /// is enumerable; the continuous part needs sampling. V8
    /// applies to the continuous component.
    Hybrid(Hybrid),
}

/// Mixed discrete × continuous cartesian shape.
///
/// Each `discrete_axes` entry is the axis size in tuples; each
/// `continuous_axes` entry is the interval the axis spans.
/// `measure` covers the continuous part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hybrid {
    /// Per-axis cardinality for the discrete axes, in
    /// declaration order.
    pub discrete_axes: Vec<u64>,
    /// Per-axis intervals for the continuous axes, in
    /// declaration order.
    pub continuous_axes: Vec<Interval>,
    /// Product measure over the continuous axes.
    pub measure: ProductMeasure,
}

/// Real interval `[lo, hi]` (or open variants) for continuous
/// sources. Unbounded sides use `f64::NEG_INFINITY` /
/// `f64::INFINITY`; the V8 integrability check determines
/// whether such intervals are valid given the measure, and V8
/// refuses an interval with a NaN end or without positive width
/// ([`Interval::defect`]).
///
/// Each end serializes exactly whatever float it holds: a finite end
/// as a number, and, in a human-readable format such as JSON, which
/// has no number for them, `inf`, `-inf` and `NaN` as those strings. A
/// `null` end, which an earlier writer made of an infinite end, reads
/// back as `-inf` for the lower end and `inf` for the upper.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// The lower end.
    #[serde(serialize_with = "write_end", deserialize_with = "lower_end")]
    pub lo: f64,
    /// The upper end.
    #[serde(serialize_with = "write_end", deserialize_with = "upper_end")]
    pub hi: f64,
    /// Whether the lower end is excluded.
    pub lo_open: bool,
    /// Whether the upper end is excluded.
    pub hi_open: bool,
}

/// An interval's end as written: the number itself, or, in a
/// human-readable format, `inf`, `-inf` or `NaN` for an end that is not
/// finite, so that reading it back gives the same float.
fn write_end<S: serde::Serializer>(end: &f64, s: S) -> Result<S::Ok, S::Error> {
    if end.is_finite() || !s.is_human_readable() {
        return s.serialize_f64(*end);
    }
    s.serialize_str(if end.is_nan() {
        "NaN"
    } else if *end > 0.0 {
        "inf"
    } else {
        "-inf"
    })
}

/// An interval's end as serialized: a number, one of the strings
/// [`write_end`] writes, or `null`, which reads as `null_is`.
fn read_end<'de, D: serde::Deserializer<'de>>(d: D, null_is: f64) -> Result<f64, D::Error> {
    struct End(f64);
    impl<'v> serde::de::Visitor<'v> for End {
        type Value = f64;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a number, `inf`, `-inf`, `NaN`, or null")
        }
        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<f64, E> {
            Ok(v)
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<f64, E> {
            Ok(v as f64)
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<f64, E> {
            Ok(v as f64)
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<f64, E> {
            match v {
                "inf" => Ok(f64::INFINITY),
                "-inf" => Ok(f64::NEG_INFINITY),
                "NaN" => Ok(f64::NAN),
                other => Err(E::custom(format!(
                    "an interval end is a number, `inf`, `-inf` or `NaN`, not `{other}`"
                ))),
            }
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<f64, E> {
            Ok(self.0)
        }
        fn visit_none<E: serde::de::Error>(self) -> Result<f64, E> {
            Ok(self.0)
        }
        fn visit_some<S: serde::Deserializer<'v>>(self, d: S) -> Result<f64, S::Error> {
            d.deserialize_any(self)
        }
    }
    if d.is_human_readable() {
        d.deserialize_any(End(null_is))
    } else {
        f64::deserialize(d)
    }
}

/// An interval's lower end as serialized, `null` being `-inf`.
fn lower_end<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    read_end(d, f64::NEG_INFINITY)
}

/// An interval's upper end as serialized, `null` being `inf`.
fn upper_end<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    read_end(d, f64::INFINITY)
}

impl std::fmt::Display for Interval {
    /// The interval in mathematical notation, `[1.0, 0.0)`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{:?}, {:?}{}",
            if self.lo_open { '(' } else { '[' },
            self.lo,
            self.hi,
            if self.hi_open { ')' } else { ']' }
        )
    }
}

impl Interval {
    /// Why the interval cannot carry a measure, or `None` when it can.
    /// An end that is NaN bounds nothing, and an interval whose lower
    /// end is not below its upper end has no width: inverted
    /// (`1.0..0.0`) it holds no point, and empty (`1.0..1.0`) or a
    /// single point (`1.0..=1.0`) it has zero length, so no measure on
    /// it can be normalized to draw from (comprehension_forms.md §5
    /// V8). A source that is one value is a list, `[1.0]`.
    pub fn defect(&self) -> Option<String> {
        if self.lo.is_nan() || self.hi.is_nan() {
            return Some(format!(
                "the interval {self} has an end that is not a number"
            ));
        }
        if self.lo > self.hi {
            return Some(format!(
                "the interval {self} is inverted: its lower end is above its upper end"
            ));
        }
        if self.lo == self.hi {
            return Some(format!(
                "the interval {self} has no width: a continuous source needs a lower end below \
                 its upper end (one value is written as a list, `[{:?}]`)",
                self.lo
            ));
        }
        None
    }

    /// Closed-closed interval `[lo, hi]`.
    pub fn closed(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: false,
            hi_open: false,
        }
    }

    /// Half-open `[lo, hi)`.
    pub fn half_open(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: false,
            hi_open: true,
        }
    }

    /// Open interval `(lo, hi)`.
    pub fn open(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            lo_open: true,
            hi_open: true,
        }
    }

    /// `true` if the interval has finite Lebesgue measure
    /// (both endpoints finite). Used by V8's integrability
    /// check together with the measure variant.
    pub fn is_bounded(&self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }
}

/// Product measure over one or more continuous axes.
///
/// `Uniform` is the Lebesgue measure scaled by interval width
/// (requires bounded intervals; V8 rejects unbounded + Uniform).
/// `Named(D)` is a probability distribution with proper density
/// over its declared support — Normal, Exponential, Pareto,
/// Beta, etc. `Product(_)` carries a per-axis product of measures
/// for K-D continuous cartesians.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProductMeasure {
    /// Lebesgue measure scaled to the interval; needs bounded intervals.
    Uniform,
    /// A named probability distribution over its support.
    Named(MeasureName),
    /// One measure per axis.
    Product(Vec<ProductMeasure>),
}

impl ProductMeasure {
    /// `true` if this measure has finite total mass given the
    /// supplied intervals. Used by V8.
    ///
    /// - `Uniform` is integrable iff every interval is bounded.
    /// - `Named(D)` is integrable per its distribution: proper
    ///   probability distributions are always integrable
    ///   (they have unit total mass by definition).
    /// - `Product(children)` is integrable iff every child is.
    pub fn is_integrable(&self, intervals: &[Interval]) -> bool {
        match self {
            ProductMeasure::Uniform => intervals.iter().all(Interval::is_bounded),
            ProductMeasure::Named(name) => name.is_proper_probability_measure(),
            ProductMeasure::Product(children) => {
                if children.len() != intervals.len() {
                    return false;
                }
                children
                    .iter()
                    .zip(intervals.iter())
                    .all(|(m, i)| m.is_integrable(std::slice::from_ref(i)))
            }
        }
    }
}

/// A measure's parameter outside its domain
/// ([`MeasureName::parameter_positive`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParameterOutOfDomain {
    /// The measure.
    pub measure: MeasureName,
    /// The parameter, by its name.
    pub parameter: &'static str,
    /// Whether its domain is the numbers above zero; otherwise it is
    /// every finite number.
    pub positive: bool,
    /// The value given.
    pub value: f64,
}

impl ParameterOutOfDomain {
    /// The parameter's domain in words.
    pub fn domain(&self) -> &'static str {
        if self.positive {
            "a finite number greater than 0"
        } else {
            "a finite number"
        }
    }
}

impl std::fmt::Display for ParameterOutOfDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the measure `{}`'s parameter {} is {}; found {:?}",
            self.measure.text(),
            self.parameter,
            self.domain(),
            self.value
        )
    }
}

/// Named continuous distribution. A closed enum, per
/// comprehension_forms.md §10.7.5's "User-defined extensions"
/// non-goal: a new distribution is a coordinated addition to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeasureName {
    /// The normal distribution.
    Normal,
    /// The exponential distribution.
    Exponential,
    /// The Pareto distribution.
    Pareto,
    /// The beta distribution.
    Beta,
    /// The log-normal distribution.
    LogNormal,
    /// The gamma distribution.
    Gamma,
    /// The uniform distribution on `[0, 1]`.
    Uniform01,
}

impl MeasureName {
    /// All currently-named distributions are proper probability
    /// measures (unit total mass). V8 accepts them on any
    /// interval that matches the distribution's support.
    pub fn is_proper_probability_measure(self) -> bool {
        true
    }

    /// The distribution's parameters, in the order a
    /// `Source::Distribution`'s `params` lists them:
    ///
    /// | Measure | Parameters | Support |
    /// |---|---|---|
    /// | `Normal` | mean, stddev | (-∞, ∞) |
    /// | `Exponential` | rate | [0, ∞) |
    /// | `Pareto` | scale, shape | [scale, ∞) |
    /// | `Beta` | alpha, beta | [0, 1] |
    /// | `LogNormal` | mean, stddev (of the log) | (0, ∞) |
    /// | `Gamma` | shape, scale | [0, ∞) |
    /// | `Uniform01` | none | [0, 1] |
    pub fn parameter_names(self) -> &'static [&'static str] {
        match self {
            MeasureName::Normal | MeasureName::LogNormal => &["mean", "stddev"],
            MeasureName::Exponential => &["rate"],
            MeasureName::Pareto => &["scale", "shape"],
            MeasureName::Beta => &["alpha", "beta"],
            MeasureName::Gamma => &["shape", "scale"],
            MeasureName::Uniform01 => &[],
        }
    }

    /// The standard parameters, used when a source names the
    /// measure without parameters: `Normal(0, 1)`, `Exponential(1)`,
    /// `Pareto(1, 1)`, `Beta(1, 1)`, `LogNormal(0, 1)`, `Gamma(1, 1)`.
    pub fn default_params(self) -> &'static [f64] {
        match self {
            MeasureName::Normal | MeasureName::LogNormal => &[0.0, 1.0],
            MeasureName::Exponential => &[1.0],
            MeasureName::Pareto | MeasureName::Beta | MeasureName::Gamma => &[1.0, 1.0],
            MeasureName::Uniform01 => &[],
        }
    }

    /// Whether each parameter, in [`MeasureName::parameter_names`]'s
    /// order, must be greater than zero. A location (a mean) is any
    /// finite number; a spread, a rate, a scale and a shape are
    /// positive, since at zero the measure collapses to a point or has
    /// no density, and below it the formula draws a mirrored or
    /// undefined measure, not the one named:
    ///
    /// | Measure | Domain |
    /// |---|---|
    /// | `normal(mean, stddev)` | mean finite, stddev > 0 |
    /// | `exponential(rate)` | rate > 0 |
    /// | `pareto(scale, shape)` | scale > 0, shape > 0 |
    /// | `beta(alpha, beta)` | alpha > 0, beta > 0 |
    /// | `log_normal(mean, stddev)` | mean finite, stddev > 0 |
    /// | `gamma(shape, scale)` | shape > 0, scale > 0 |
    pub fn parameter_positive(self) -> &'static [bool] {
        match self {
            MeasureName::Normal | MeasureName::LogNormal => &[false, true],
            MeasureName::Exponential => &[true],
            MeasureName::Pareto | MeasureName::Beta | MeasureName::Gamma => &[true, true],
            MeasureName::Uniform01 => &[],
        }
    }

    /// The first of `params` outside its parameter's domain
    /// ([`MeasureName::parameter_positive`]): a value that is not
    /// finite, or one that is not above zero where the parameter must
    /// be. `params` holds the measure's count of parameters.
    pub fn parameter_out_of_domain(self, params: &[f64]) -> Option<ParameterOutOfDomain> {
        self.parameter_names()
            .iter()
            .zip(self.parameter_positive())
            .zip(params)
            .find_map(|((&parameter, &positive), &value)| {
                let inside = value.is_finite() && (!positive || value > 0.0);
                (!inside).then_some(ParameterOutOfDomain {
                    measure: self,
                    parameter,
                    positive,
                    value,
                })
            })
    }

    /// The parameters as the sampler takes them: `params` when it
    /// has the measure's count and each is inside its domain, the
    /// standard parameters when it is empty, and an error naming the
    /// expected parameters, or the measure, the parameter, its domain
    /// and the value outside it, otherwise.
    pub fn resolve_params(self, params: &[f64]) -> Result<Vec<f64>, String> {
        let names = self.parameter_names();
        if params.is_empty() {
            return Ok(self.default_params().to_vec());
        }
        if params.len() != names.len() {
            return Err(format!(
                "{self:?} takes {} parameter(s) ({}); found {}",
                names.len(),
                names.join(", "),
                params.len()
            ));
        }
        if let Some(out) = self.parameter_out_of_domain(params) {
            return Err(out.to_string());
        }
        Ok(params.to_vec())
    }

    /// The measure's name in comprehension source text, the spelling
    /// a clause writes: `normal(0, 1)`, `log_normal(0, 0.5)`.
    pub fn text(self) -> &'static str {
        match self {
            MeasureName::Normal => "normal",
            MeasureName::Exponential => "exponential",
            MeasureName::Pareto => "pareto",
            MeasureName::Beta => "beta",
            MeasureName::LogNormal => "log_normal",
            MeasureName::Gamma => "gamma",
            MeasureName::Uniform01 => "uniform01",
        }
    }

    /// The measure a source-text name denotes, or `None` when the
    /// name is not one of the closed set (comprehension_forms.md
    /// §10.7.5): the caller reads
    /// the text as something else, a generator call for one.
    pub fn from_text(name: &str) -> Option<Self> {
        [
            MeasureName::Normal,
            MeasureName::Exponential,
            MeasureName::Pareto,
            MeasureName::Beta,
            MeasureName::LogNormal,
            MeasureName::Gamma,
            MeasureName::Uniform01,
        ]
        .into_iter()
        .find(|m| m.text() == name)
    }

    /// The measure's own support under `params`, the interval a
    /// source that names no narrower one draws from. A Pareto's
    /// support starts at its scale; every other measure's is fixed.
    pub fn support(self, params: &[f64]) -> Interval {
        let p = self
            .resolve_params(params)
            .unwrap_or_else(|_| self.default_params().to_vec());
        let inf = f64::INFINITY;
        match self {
            MeasureName::Normal => Interval::open(-inf, inf),
            MeasureName::Exponential | MeasureName::Gamma => Interval {
                lo: 0.0,
                hi: inf,
                lo_open: false,
                hi_open: true,
            },
            MeasureName::Pareto => Interval {
                lo: p[0],
                hi: inf,
                lo_open: false,
                hi_open: true,
            },
            MeasureName::LogNormal => Interval {
                lo: 0.0,
                hi: inf,
                lo_open: true,
                hi_open: true,
            },
            MeasureName::Beta | MeasureName::Uniform01 => Interval::closed(0.0, 1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unbounded interval, the support of `normal` or of
    /// `exponential`, survives the JSON a producer binding and a tile
    /// skeleton carry it in.
    #[test]
    fn an_unbounded_interval_round_trips_through_json() {
        for interval in [
            Interval::open(f64::NEG_INFINITY, f64::INFINITY),
            Interval::half_open(0.0, f64::INFINITY),
            Interval::closed(-1.5, 2.5),
        ] {
            let json = serde_json::to_string(&interval).unwrap();
            let back: Interval = serde_json::from_str(&json).unwrap();
            assert_eq!(back, interval, "{json}");
        }
    }

    /// Every float an end can hold reads back as itself: a NaN or an
    /// infinite end, at either position, keeps its value, and a `null`
    /// an earlier writer made of an infinite end reads by position.
    #[test]
    fn every_end_round_trips_exactly() {
        let ends = [
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            -1.5,
            0.0,
            f64::MIN_POSITIVE,
        ];
        for lo in ends {
            for hi in ends {
                let interval = Interval::half_open(lo, hi);
                let json = serde_json::to_string(&interval).unwrap();
                let back: Interval = serde_json::from_str(&json).unwrap();
                assert_eq!(back.lo.to_bits(), lo.to_bits(), "{json}");
                assert_eq!(back.hi.to_bits(), hi.to_bits(), "{json}");
            }
        }
        let legacy: Interval =
            serde_json::from_str(r#"{"lo":null,"hi":null,"lo_open":true,"hi_open":true}"#).unwrap();
        assert_eq!(legacy, Interval::open(f64::NEG_INFINITY, f64::INFINITY));
    }

    /// An interval carries a measure only with a lower end below its
    /// upper end and no NaN end.
    #[test]
    fn an_interval_without_positive_width_has_a_defect() {
        assert_eq!(Interval::half_open(0.0, 1.0).defect(), None);
        assert_eq!(
            Interval::open(f64::NEG_INFINITY, f64::INFINITY).defect(),
            None
        );
        for (interval, says) in [
            (Interval::half_open(1.0, 0.0), "inverted"),
            (Interval::half_open(1.0, 1.0), "no width"),
            (Interval::closed(1.0, 1.0), "no width"),
            (Interval::closed(f64::NAN, 1.0), "not a number"),
            (Interval::closed(0.0, f64::NAN), "not a number"),
        ] {
            let defect = interval.defect().expect("a defect");
            assert!(defect.contains(says), "{interval}: {defect}");
        }
    }

    /// Each measure refuses a parameter outside its domain, naming the
    /// measure, the parameter, the domain and the value; a location
    /// takes any finite number.
    #[test]
    fn each_measure_refuses_a_parameter_outside_its_domain() {
        for (measure, params, parameter) in [
            (MeasureName::Normal, [0.0, 0.0], "stddev"),
            (MeasureName::Normal, [0.0, -1.0], "stddev"),
            (MeasureName::LogNormal, [0.0, 0.0], "stddev"),
            (MeasureName::Pareto, [0.0, 1.0], "scale"),
            (MeasureName::Pareto, [1.0, -1.0], "shape"),
            (MeasureName::Beta, [0.0, 0.0], "alpha"),
            (MeasureName::Beta, [1.0, 0.0], "beta"),
            (MeasureName::Gamma, [-1.0, 1.0], "shape"),
            (MeasureName::Gamma, [1.0, 0.0], "scale"),
            (MeasureName::Normal, [f64::NAN, 1.0], "mean"),
        ] {
            let out = measure.parameter_out_of_domain(&params).expect("refused");
            assert_eq!(out.parameter, parameter, "{measure:?} {params:?}");
            let message = measure.resolve_params(&params).unwrap_err();
            assert!(message.contains(measure.text()), "{message}");
            assert!(message.contains(parameter), "{message}");
        }
        for (measure, params) in [
            (MeasureName::Exponential, &[0.0][..]),
            (MeasureName::Exponential, &[-2.0][..]),
            (MeasureName::Exponential, &[f64::INFINITY][..]),
        ] {
            let out = measure.parameter_out_of_domain(params).expect("refused");
            assert_eq!(out.parameter, "rate");
            assert_eq!(
                out.to_string(),
                format!(
                    "the measure `exponential`'s parameter rate is a finite number greater than 0; \
                     found {:?}",
                    params[0]
                )
            );
        }
        assert!(MeasureName::Normal.resolve_params(&[-5.0, 0.5]).is_ok());
        assert!(MeasureName::LogNormal.resolve_params(&[-5.0, 0.5]).is_ok());
        for measure in [
            MeasureName::Normal,
            MeasureName::Exponential,
            MeasureName::Pareto,
            MeasureName::Beta,
            MeasureName::LogNormal,
            MeasureName::Gamma,
            MeasureName::Uniform01,
        ] {
            assert_eq!(
                measure.parameter_out_of_domain(measure.default_params()),
                None,
                "{measure:?}'s standard parameters are inside its domain"
            );
        }
    }

    #[test]
    fn bounded_interval_is_bounded() {
        assert!(Interval::closed(0.0, 1.0).is_bounded());
        assert!(Interval::open(-1.0, 1.0).is_bounded());
    }

    #[test]
    fn unbounded_interval_is_not_bounded() {
        let i = Interval {
            lo: 0.0,
            hi: f64::INFINITY,
            lo_open: false,
            hi_open: true,
        };
        assert!(!i.is_bounded());
    }

    #[test]
    fn uniform_integrable_on_bounded_interval() {
        let m = ProductMeasure::Uniform;
        assert!(m.is_integrable(&[Interval::closed(0.0, 1.0)]));
    }

    #[test]
    fn uniform_not_integrable_on_unbounded_interval() {
        let m = ProductMeasure::Uniform;
        let unbounded = Interval {
            lo: 0.0,
            hi: f64::INFINITY,
            lo_open: false,
            hi_open: true,
        };
        assert!(!m.is_integrable(&[unbounded]));
    }

    #[test]
    fn named_measure_always_integrable() {
        let m = ProductMeasure::Named(MeasureName::Normal);
        let unbounded = Interval {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            lo_open: true,
            hi_open: true,
        };
        assert!(m.is_integrable(&[unbounded]));
    }

    #[test]
    fn product_measure_requires_matching_arity() {
        let m = ProductMeasure::Product(vec![ProductMeasure::Uniform, ProductMeasure::Uniform]);
        assert!(m.is_integrable(&[Interval::closed(0.0, 1.0), Interval::closed(0.0, 1.0)]));
        assert!(!m.is_integrable(&[Interval::closed(0.0, 1.0)]));
    }

    #[test]
    fn cardinality_class_round_trip_serde() {
        let c = CardinalityClass::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let json = serde_json::to_string(&c).unwrap();
        let back: CardinalityClass = serde_json::from_str(&json).unwrap();
        assert_eq!(c, back);
    }
}

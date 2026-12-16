// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Element, membership and set operations over every vector carrier and
//! over a list of strings, and elementwise equality.
//!
//! The float vector nodes ([`super::vector_math`]) compute over
//! embeddings; these read a vector as a *list*: how many elements, what
//! is at an index, which is the least and the greatest, does a value
//! appear, where, how many are below a bound, and how two lists compare
//! as sets. A host holding a list of ordinals — the records matching a
//! label, the queries matching a predicate — asks these the questions
//! it would otherwise ask a counter, and a host holding a row of stored
//! distances asks them of a float list.
//!
//! That is the point of them. A rank ("how many matching records come
//! before this one") and a cardinality ("how many match at all") look
//! like things a counter produces as records go by, but both are pure
//! functions of the list and the record: the rank is the position, the
//! cardinality is the length. Written that way the answer is owned by
//! its inputs, replays from its coordinates, and agrees on every engine
//! and every fiber, where a counter's answer depends on how many times
//! it was called ([Runtime Model](../../polydat/docs/design/runtime_model.md)
//! §9.1, "No state across pulls").
//!
//! Every family has one name a program calls, `vec_len`, `vec_at`,
//! `vec_slice`, `vec_tail`, `vec_last`, `vec_min`, `vec_max`,
//! `vec_contains`, `vec_position`, `vec_count_below`,
//! `vec_intersect_count`, `vec_set_eq` and `vec_eq`, resolved by the
//! lane of its list (`Overload::by_lane`): `vec_len(v)` over a `vec_i32`
//! builds `vec_len_i32`. The lane-suffixed forms below stay callable by
//! name. `x[i]` and `x[lo..hi]` are `vec_at` and `vec_slice` written as
//! the grammar's postfix (polydat_grammar.md §6.4).
//!
//! A list is also made here: `vec_of_u64`, `vec_of_i64`, `vec_of_f64`,
//! `vec_of_bool` and `vec_of_str` are the lists a list literal with an
//! element computed per cycle builds (polydat_grammar.md §2.5), the
//! literal being their one name. A slice and a tail hold the elements of
//! their range that the list has, so they always exist; an element that
//! does not exist, `vec_at` past the end or `vec_last` of an empty list,
//! is `None`.
//!
//! Every family exists for every numeric carrier, `<t>` one of `i8`,
//! `i16`, `i32`, `i64`, `u64`, `f16`, `f32` and `f64`: `vec_len_<t>`,
//! `vec_at_<t>`, `vec_min_<t>`, `vec_max_<t>`, `vec_contains_<t>`,
//! `vec_position_<t>`, `vec_count_below_<t>`, `vec_intersect_count_<t>`,
//! `vec_set_eq_<t>` and `vec_eq_<t>`. The carrier is part of the wire's
//! type and polydat does not silently convert one to another, so each
//! family is one definition, `list_nodes!` (and `ordered_list_nodes!`
//! for the families that order elements), instantiated per carrier. An
//! element reads as the carrier's wide scalar, exactly: a signed
//! integer element as an `i64`, a `u64` element as itself and a float
//! one as an `f64`, so the value a node is asked about (`x`) is of that
//! type too.
//!
//! A list of truth values (`vec_bool`) has the families that do not
//! order elements, `<t>` = `bool`: `vec_len_bool`, `vec_at_bool`,
//! `vec_contains_bool`, `vec_position_bool`, `vec_intersect_count_bool`,
//! `vec_set_eq_bool` and `vec_eq_bool`, each element a `bool`, and
//! `vec_count_true_bool` (and `vec_count_true`), how many elements hold,
//! where a numeric list has `vec_sum`. It has no form of its own of the
//! families that order elements or add them (`vec_min`, `vec_max`,
//! `vec_count_below`, `vec_sum`, `vec_mean`, `vec_variance`): a `bool`
//! list reaches those by its widening to `vec_u64`, each `true` a `1`,
//! as `min` and `sum` read a `bool` in the `u64` family, the `u64` form
//! being the first each name lists.
//!
//! A question with a yes or no answer answers a `bool`:
//! `vec_contains_<t>`, `vec_set_eq_<t>` and `vec_eq_<t>`, so each reads
//! as written under `!`, `&&`, `||` and `if`. A count or a position is
//! a `u64`: `vec_len_<t>`, `vec_position_<t>`, `vec_count_below_<t>`
//! and `vec_intersect_count_<t>`.
//!
//! Integer elements compare as integers. Float elements compare as IEEE
//! numbers, as `f64_eq` and `f64_lt` do: a NaN equals nothing, itself
//! included, and is below nothing, and `-0.0` equals `0.0`. So a NaN is
//! in no list (`vec_contains` is `false`, `vec_position` the length), counts
//! in no intersection, and a list holding one is set-equal to no list,
//! itself included. `vec_min` and `vec_max` order as IEEE 754-2019
//! `minimum` and `maximum` do: a NaN element makes the answer that NaN,
//! and `-0.0` is below `0.0`. `vec_eq` compares the lists element by
//! element in the same way, so a list holding a NaN equals no list,
//! itself included, and `[-0.0]` equals `[0.0]`.
//!
//! A list of strings (`vec_str`) has the same families, `<t>` = `str`:
//! `vec_len_str`, `vec_at_str`, `vec_min_str`, `vec_max_str`,
//! `vec_contains_str`, `vec_position_str`, `vec_count_below_str`,
//! `vec_intersect_count_str`, `vec_set_eq_str` and `vec_eq_str`. An
//! element reads as a `str`, shared with the list rather than copied,
//! and the value asked about (`x`) is a `str`. Two strings are equal
//! when their bytes are, and they order by their bytes, as Rust's `str`
//! orders them: `"B"` is below `"a"`, and `"a"` below `"ab"`. There is
//! no string equal to nothing, so every string is in a list holding it
//! and a list is set-equal to itself.
//!
//! An index or a value that is out of range answers rather than
//! panicking, because a miss is an ordinary result here: `vec_position`
//! returns the length when the value is absent, which is "past the end"
//! and the same convention `vec_len` bounds.
//!
//! A value that does not exist is `None`, never a number made up for
//! it ([None Semantics](../../polydat/docs/design/none_semantics.md)):
//! `vec_at` past the end and `vec_min`/`vec_max` of an empty list answer
//! `None`, which propagates to whatever reads them. A count of nothing
//! is a real `0`: `vec_len`, `vec_count_below` and
//! `vec_intersect_count` answer it for an empty list.

use polydat::ast::PortType;
use polydat::dsl::registry::{Overload, OverloadForm};
use polydat::half::f16;
use std::collections::BTreeSet;
use std::sync::Arc;

/// An element of a vector carrier, read as a list element.
///
/// Each carrier's element widens exactly to its [`ListElem::Wide`]
/// scalar, and every list operation is written once over that scalar.
trait ListElem: Copy {
    /// The scalar the element reads as: `i64` for an integer carrier,
    /// `f64` for a float one.
    type Wide: WideScalar;

    /// The element as its wide scalar, exactly.
    fn wide(self) -> Self::Wide;
}

/// The wide scalar a list element reads as, with the order and
/// equality the list operations use.
trait WideScalar: Copy + PartialOrd {
    /// The lesser of two values; a NaN, if either is one, the first.
    /// `-0.0` is below `0.0`.
    fn least(self, other: Self) -> Self;

    /// The greater of two values; a NaN, if either is one, the first.
    /// `0.0` is above `-0.0`.
    fn greatest(self, other: Self) -> Self;

    /// A key two values share exactly when they are equal, or `None`
    /// for a value equal to nothing (a NaN).
    fn set_key(self) -> Option<u64>;
}

impl WideScalar for i64 {
    fn least(self, other: Self) -> Self {
        self.min(other)
    }

    fn greatest(self, other: Self) -> Self {
        self.max(other)
    }

    fn set_key(self) -> Option<u64> {
        Some(self as u64)
    }
}

impl WideScalar for u64 {
    fn least(self, other: Self) -> Self {
        self.min(other)
    }

    fn greatest(self, other: Self) -> Self {
        self.max(other)
    }

    fn set_key(self) -> Option<u64> {
        Some(self)
    }
}

/// A truth value as a list element. polydat orders no truth values, so
/// no list node instantiates [`WideScalar::least`] or
/// [`WideScalar::greatest`] over `bool` (`ordered_list_nodes!` names no
/// `bool` carrier); they answer `false < true` as Rust orders `bool`.
impl WideScalar for bool {
    fn least(self, other: Self) -> Self {
        self & other
    }

    fn greatest(self, other: Self) -> Self {
        self | other
    }

    fn set_key(self) -> Option<u64> {
        Some(u64::from(self))
    }
}

impl WideScalar for f64 {
    fn least(self, other: Self) -> Self {
        match (self.is_nan(), other.is_nan()) {
            (true, _) => self,
            (_, true) => other,
            _ if self == other => {
                // Equal values differ only in the sign of a zero.
                if self.is_sign_negative() { self } else { other }
            }
            _ if self < other => self,
            _ => other,
        }
    }

    fn greatest(self, other: Self) -> Self {
        match (self.is_nan(), other.is_nan()) {
            (true, _) => self,
            (_, true) => other,
            _ if self == other => {
                if self.is_sign_negative() {
                    other
                } else {
                    self
                }
            }
            _ if self > other => self,
            _ => other,
        }
    }

    fn set_key(self) -> Option<u64> {
        if self.is_nan() {
            None
        } else if self == 0.0 {
            Some(0.0f64.to_bits())
        } else {
            Some(self.to_bits())
        }
    }
}

/// An integer carrier's element: an `i64`, compared by value.
macro_rules! int_elem {
    ($($t:ident),+) => {$(
        impl ListElem for $t {
            type Wide = i64;
            fn wide(self) -> i64 {
                i64::from(self)
            }
        }
    )+};
}

int_elem!(i8, i16, i32, i64);

/// A float carrier's element: an `f64`, widened exactly.
macro_rules! float_elem {
    ($($t:ident),+) => {$(
        impl ListElem for $t {
            type Wide = f64;
            fn wide(self) -> f64 {
                f64::from(self)
            }
        }
    )+};
}

float_elem!(f16, f32, f64);

/// A `u64` element: itself, compared by value.
impl ListElem for u64 {
    type Wide = u64;
    fn wide(self) -> u64 {
        self
    }
}

/// A `bool` element: itself.
impl ListElem for bool {
    type Wide = bool;
    fn wide(self) -> bool {
        self
    }
}

/// The element at `i`, or `None` past the end.
fn at<T: ListElem>(v: &[T], i: u64) -> Option<T::Wide> {
    v.get(usize::try_from(i).ok()?).copied().map(T::wide)
}

/// The least element, or `None` for an empty list.
fn least<T: ListElem>(v: &[T]) -> Option<T::Wide> {
    v.iter().map(|e| e.wide()).reduce(WideScalar::least)
}

/// The greatest element, or `None` for an empty list.
fn greatest<T: ListElem>(v: &[T]) -> Option<T::Wide> {
    v.iter().map(|e| e.wide()).reduce(WideScalar::greatest)
}

/// The index of the first element equal to `x`, if any.
fn position_of<T: ListElem>(v: &[T], x: T::Wide) -> Option<usize> {
    v.iter().position(|e| e.wide() == x)
}

/// How many elements are below `x`.
fn count_below<T: ListElem>(v: &[T], x: T::Wide) -> u64 {
    v.iter().filter(|e| e.wide() < x).count() as u64
}

/// The distinct values of a list as set keys, or `None` when it holds
/// a value equal to nothing, which no set holds.
fn value_set<T: ListElem>(v: &[T]) -> Option<BTreeSet<u64>> {
    v.iter().map(|e| e.wide().set_key()).collect()
}

/// How many distinct values appear in both lists. A value equal to
/// nothing appears in neither.
fn intersect_count<T: ListElem>(a: &[T], b: &[T]) -> u64 {
    let keys = |v: &[T]| -> BTreeSet<u64> { v.iter().filter_map(|e| e.wide().set_key()).collect() };
    keys(a).intersection(&keys(b)).count() as u64
}

/// Whether every element of each list equals an element of the other.
fn set_eq<T: ListElem>(a: &[T], b: &[T]) -> bool {
    match (value_set(a), value_set(b)) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

/// The list nodes of each carrier `$t`, whose elements read as `$wide`,
/// that do not order elements. Each family is defined here once; the
/// invocation below names the carriers.
macro_rules! list_nodes {
    ($($t:ident => $wide:ident),+ $(,)?) => { paste::paste! { $(
        #[doc = "`vec_len_" $t "(v)` — how many elements the list holds."]
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_len_ $t>](v: &[$t]) -> u64 {
            v.len() as u64
        }

        #[doc = "`vec_at_" $t "(v, i)` — the element at `i`, as an `" $wide "`, or `None` past the end."]
        ///
        /// Out of range answers rather than failing: there is no element
        /// there, and `None` says so to whatever reads it, which a `0`
        /// would not, since `0` can be an element. A caller with a
        /// fallback in mind writes `default_or(vec_at_<t>(v, i), d)`.
        /// The element widens exactly, so two float elements equal as
        /// stored compare equal through `f64_eq`.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_at_ $t>](v: &[$t], i: u64) -> Option<$wide> {
            at(v, i)
        }

        #[doc = "`vec_contains_" $t "(v, x)` — `true` when an element equals `x`, else `false`."]
        ///
        /// A float element equals `x` as an IEEE number: a NaN equals
        /// nothing, and `-0.0` equals `0.0`.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_contains_ $t>](v: &[$t], x: $wide) -> bool {
            position_of(v, x).is_some()
        }

        #[doc = "`vec_position_" $t "(v, x)` — the index of the first element equal to `x`, or the list's length when none is."]
        ///
        /// The length is "past the end", so a caller can branch on
        /// `pos == vec_len_<t>(v)` without a second sentinel, and a rank
        /// over a sorted list of ordinals reads directly as the
        /// position. A float element equals `x` as an IEEE number: a NaN
        /// is never found, and `-0.0` is found where `0.0` is.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_position_ $t>](v: &[$t], x: $wide) -> u64 {
            position_of(v, x).unwrap_or(v.len()) as u64
        }

        #[doc = "`vec_intersect_count_" $t "(a, b)` — how many *distinct* values appear in both lists."]
        ///
        /// Distinct, because this answers "how much do these two sets
        /// overlap", which a repeated value would otherwise inflate. A
        /// caller wanting the multiset count writes the fold it means.
        /// Float values are equal as IEEE numbers: `-0.0` and `0.0` are
        /// one value, and a NaN is in neither list.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_intersect_count_ $t>](a: &[$t], b: &[$t]) -> u64 {
            intersect_count(a, b)
        }

        #[doc = "`vec_set_eq_" $t "(a, b)` — `true` when both lists hold the same set of values, whatever their order or repetition."]
        ///
        /// Float values are equal as IEEE numbers: `-0.0` and `0.0` are
        /// one value, and a NaN equals nothing, so a list holding one is
        /// set-equal to no list, itself included.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_set_eq_ $t>](a: &[$t], b: &[$t]) -> bool {
            set_eq(a, b)
        }

        #[doc = "`vec_eq_" $t "(a, b)` — `true` when both vectors have the same length and every element pair is equal, in order."]
        ///
        /// Order and repetition count, unlike `vec_set_eq_<t>`. An
        /// integer element is compared by value and a float one as an
        /// IEEE number, as `f64_eq` compares it: a NaN equals nothing,
        /// so a list holding one equals no list, itself included, and
        /// `-0.0` equals `0.0`. A length mismatch is `false`, never a
        /// failure, and two empty lists are equal.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_eq_ $t>](a: &[$t], b: &[$t]) -> bool {
            // Slice equality compares element by element with each
            // carrier's `PartialEq`, which is IEEE equality for `f16`,
            // `f32` and `f64` and value equality for the integers.
            a == b
        }
    )+ } };
}

list_nodes! {
    i8 => i64,
    i16 => i64,
    i32 => i64,
    i64 => i64,
    u64 => u64,
    f16 => f64,
    f32 => f64,
    f64 => f64,
    bool => bool,
}

/// The list nodes that order elements, of each carrier `$t` whose
/// elements read as `$wide`: every numeric carrier, and no `bool`,
/// which polydat does not order.
macro_rules! ordered_list_nodes {
    ($($t:ident => $wide:ident),+ $(,)?) => { paste::paste! { $(
        #[doc = "`vec_min_" $t "(v)` — the smallest element, as an `" $wide "`, or `None` for an empty list, which has no smallest element."]
        ///
        /// Over a float list a NaN element is the answer, as IEEE
        /// 754-2019 `minimum` answers it, and `-0.0` is below `0.0`.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_min_ $t>](v: &[$t]) -> Option<$wide> {
            least(v)
        }

        #[doc = "`vec_max_" $t "(v)` — the largest element, as an `" $wide "`, or `None` for an empty list, which has no largest element."]
        ///
        /// Over a float list a NaN element is the answer, as IEEE
        /// 754-2019 `maximum` answers it, and `0.0` is above `-0.0`.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_max_ $t>](v: &[$t]) -> Option<$wide> {
            greatest(v)
        }

        #[doc = "`vec_count_below_" $t "(v, x)` — how many elements are less than `x`."]
        ///
        /// The rank of a record among the matching ones, without
        /// requiring the list to be sorted or the record to be in it,
        /// which `vec_position_<t>` both do. A float NaN is below
        /// nothing and nothing is below it, and `-0.0` is not below
        /// `0.0`.
        #[polydat::polydat_node(category = Comparison)]
        fn [<vec_count_below_ $t>](v: &[$t], x: $wide) -> u64 {
            count_below(v, x)
        }

    )+ } };
}

ordered_list_nodes! {
    i8 => i64,
    i16 => i64,
    i32 => i64,
    i64 => i64,
    u64 => u64,
    f16 => f64,
    f32 => f64,
    f64 => f64,
}

/// `vec_count_true_bool(v)` — how many elements of a list of truth
/// values are `true`; `0` for an empty list.
///
/// What a `bool` list has where a numeric one has `vec_sum`: a count is
/// what adding verdicts means, so it reads the list in its own lane and
/// answers a `u64` that always exists, where `vec_sum` over a
/// `vec_bool` widens a copy of it to `vec_u64` and answers the `u64`
/// sum, which may be `None`. The fraction that hold is
/// `vec_count_true(v)` over `vec_len(v)`.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_count_true_bool(v: &[bool]) -> u64 {
    v.iter().filter(|&&b| b).count() as u64
}

polydat::inventory::submit! {
    Overload::by_lane(
        "vec_count_true",
        &[OverloadForm::new(&[PortType::VecBool], "vec_count_true_bool")],
    )
}

// ── List reductions ─────────────────────────────────────────────────

/// The running mean and sum of squared deviations of `v`'s elements as
/// `f64`s, by Welford's algorithm (Welford, 1962), in the list's order:
/// `(n, mean, m2)`. The arithmetic is the standard library's
/// `welford_step`, so a list's mean and variance are the ones a `fold`
/// of `mean_of` and `variance_of` over its elements answers.
fn welford<T: Copy>(v: &[T], wide: impl Fn(T) -> f64) -> (u64, f64, f64) {
    let (mut n, mut mean, mut m2) = (0u64, 0.0f64, 0.0f64);
    for &e in v {
        let x = wide(e);
        n += 1;
        let d = x - mean;
        mean += d / n as f64;
        m2 += d * (x - mean);
    }
    (n, mean, m2)
}

/// The sum of `v`'s elements by Kahan's compensated summation (Kahan,
/// 1965), in the list's order: the arithmetic of the standard library's
/// `kahan_step`, so a list's sum is the one `sum_of` answers over its
/// elements.
fn kahan_sum<T: Copy>(v: &[T], wide: impl Fn(T) -> f64) -> f64 {
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for &e in v {
        let y = wide(e) - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// The mean and the sample variance of every carrier, `<t>` one of
/// `i8`, `i16`, `i32`, `i64`, `f16`, `f32` and `f64`.
macro_rules! list_moments {
    ($($t:ident),+ $(,)?) => { paste::paste! { $(
        #[doc = "`vec_mean_" $t "(v)` — the mean of the elements, as an `f64`, by Welford's algorithm; `None` for an empty list, which has no mean."]
        ///
        /// The companion of the standard library's `mean_of` for data
        /// that already is a list, and the same arithmetic in the same
        /// order, so the two answer alike.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_mean_ $t>](v: &[$t]) -> Option<f64> {
            let (n, mean, _) = welford(v, f64::from);
            (n > 0).then_some(mean)
        }

        #[doc = "`vec_variance_" $t "(v)` — the sample variance of the elements, the sum of their squared deviations from the mean over one less than their count, by Welford's algorithm; `None` for a list of fewer than two elements."]
        ///
        /// The companion of the standard library's `variance_of`, and
        /// the same arithmetic in the same order.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_variance_ $t>](v: &[$t]) -> Option<f64> {
            let (n, _, m2) = welford(v, f64::from);
            (n > 1).then(|| m2 / (n - 1) as f64)
        }
    )+ } };
}

list_moments!(i8, i16, i32, f16, f32, f64);

// `i64` widens to `f64` by rounding, which `f64::from` does not take.
/// `vec_mean_i64(v)` — the mean of the elements, as an `f64`, by
/// Welford's algorithm; `None` for an empty list, which has no mean.
///
/// The companion of the standard library's `mean_of` for data that
/// already is a list, and the same arithmetic in the same order: each
/// element reads as the `f64` nearest it, as `to_f64` reads it.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_mean_i64(v: &[i64]) -> Option<f64> {
    let (n, mean, _) = welford(v, |e| e as f64);
    (n > 0).then_some(mean)
}

/// `vec_variance_i64(v)` — the sample variance of the elements, the sum
/// of their squared deviations from the mean over one less than their
/// count, by Welford's algorithm; `None` for a list of fewer than two
/// elements.
///
/// The companion of the standard library's `variance_of`; each element
/// reads as the `f64` nearest it.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_variance_i64(v: &[i64]) -> Option<f64> {
    let (n, _, m2) = welford(v, |e| e as f64);
    (n > 1).then(|| m2 / (n - 1) as f64)
}

/// The sum of an integer carrier, `<t>` one of `i8`, `i16`, `i32` and
/// `i64`.
macro_rules! int_sums {
    ($($t:ident),+ $(,)?) => { paste::paste! { $(
        #[doc = "`vec_sum_" $t "(v)` — the exact sum of the elements, as an `i64`; `0` for an empty list, and `None` when the sum is outside `i64`."]
        ///
        /// Exact, never wrapped: a sum that `i64` cannot hold does not
        /// exist as an `i64`, so it is `None` rather than a wrapped
        /// number.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_sum_ $t>](v: &[$t]) -> Option<i64> {
            let sum: i128 = v.iter().map(|&e| i128::from(e)).sum();
            i64::try_from(sum).ok()
        }
    )+ } };
}

int_sums!(i8, i16, i32, i64);

/// `vec_sum_u64(v)` — the exact sum of the elements, as a `u64`; `0` for
/// an empty list, and `None` when the sum is above `u64::MAX`.
///
/// Exact, never wrapped: a sum that `u64` cannot hold does not exist as
/// a `u64`, so it is `None` rather than a wrapped number.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_sum_u64(v: &[u64]) -> Option<u64> {
    v.iter().try_fold(0u64, |sum, &e| sum.checked_add(e))
}

// `u64` widens to `f64` by rounding, which `f64::from` does not take.
/// `vec_mean_u64(v)` — the mean of the elements, as an `f64`, by
/// Welford's algorithm; `None` for an empty list, which has no mean.
///
/// The companion of the standard library's `mean_of`; each element
/// reads as the `f64` nearest it, as `to_f64` reads it.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_mean_u64(v: &[u64]) -> Option<f64> {
    let (n, mean, _) = welford(v, |e| e as f64);
    (n > 0).then_some(mean)
}

/// `vec_variance_u64(v)` — the sample variance of the elements, the sum
/// of their squared deviations from the mean over one less than their
/// count, by Welford's algorithm; `None` for a list of fewer than two
/// elements.
///
/// The companion of the standard library's `variance_of`; each element
/// reads as the `f64` nearest it.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_variance_u64(v: &[u64]) -> Option<f64> {
    let (n, _, m2) = welford(v, |e| e as f64);
    (n > 1).then(|| m2 / (n - 1) as f64)
}

/// The sum of a float carrier, `<t>` one of `f16`, `f32` and `f64`.
macro_rules! float_sums {
    ($($t:ident),+ $(,)?) => { paste::paste! { $(
        #[doc = "`vec_sum_" $t "(v)` — the sum of the elements, as an `f64`, by Kahan's compensated summation; `0.0` for an empty list."]
        ///
        /// The companion of the standard library's `sum_of`, and the
        /// same arithmetic in the same order.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_sum_ $t>](v: &[$t]) -> f64 {
            kahan_sum(v, f64::from)
        }
    )+ } };
}

float_sums!(f16, f32, f64);

/// The overloaded name of a list reduction, `vec_sum` over `vec_sum_i8`
/// through `vec_sum_f64`, resolved by the lane of its list, as the list
/// families are ([`list_overload!`]). A list of strings has no
/// reduction, and a list of truth values has `vec_count_true`.
macro_rules! reduction_overload {
    ($name:literal) => {
        polydat::inventory::submit! {
            Overload::by_lane(
                $name,
                &[
                    OverloadForm::new(&[PortType::VecU64], concat!($name, "_u64")),
                    OverloadForm::new(&[PortType::VecI8], concat!($name, "_i8")),
                    OverloadForm::new(&[PortType::VecI16], concat!($name, "_i16")),
                    OverloadForm::new(&[PortType::VecI32], concat!($name, "_i32")),
                    OverloadForm::new(&[PortType::VecI64], concat!($name, "_i64")),
                    OverloadForm::new(&[PortType::VecF16], concat!($name, "_f16")),
                    OverloadForm::new(&[PortType::VecF32], concat!($name, "_f32")),
                    OverloadForm::new(&[PortType::VecF64], concat!($name, "_f64")),
                ],
            )
        }
    };
}

reduction_overload!("vec_sum");
reduction_overload!("vec_mean");
reduction_overload!("vec_variance");

// ── A list of strings ───────────────────────────────────────────────

/// The distinct strings of a list.
fn str_set(v: &[Arc<str>]) -> BTreeSet<&str> {
    v.iter().map(|e| &**e).collect()
}

/// `vec_len_str(v)` — how many strings the list holds.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_len_str(v: &[Arc<str>]) -> u64 {
    v.len() as u64
}

/// `vec_at_str(v, i)` — the string at `i`, or `None` past the end.
///
/// Out of range answers rather than failing, as `vec_at_<t>` does for
/// every carrier: there is no string there, and `None` says so, which
/// an empty string would not, since `""` can be an element. The string
/// is shared with the list, not copied.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_at_str(v: &[Arc<str>], i: u64) -> Option<Arc<str>> {
    v.get(usize::try_from(i).ok()?).cloned()
}

/// `vec_min_str(v)` — the least string by byte order, or `None` for an
/// empty list, which has no least string.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_min_str(v: &[Arc<str>]) -> Option<Arc<str>> {
    v.iter().min().cloned()
}

/// `vec_max_str(v)` — the greatest string by byte order, or `None` for
/// an empty list, which has no greatest string.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_max_str(v: &[Arc<str>]) -> Option<Arc<str>> {
    v.iter().max().cloned()
}

/// `vec_contains_str(v, x)` — `true` when a string of the list equals
/// `x`, else `false`.
#[polydat::polydat_node(category = Comparison)]
fn vec_contains_str(v: &[Arc<str>], x: &str) -> bool {
    v.iter().any(|e| &**e == x)
}

/// `vec_position_str(v, x)` — the index of the first string equal to
/// `x`, or the list's length when none is.
///
/// The length is "past the end", as for every carrier, so a caller can
/// branch on `pos == vec_len_str(v)` without a second sentinel.
#[polydat::polydat_node(category = Comparison)]
fn vec_position_str(v: &[Arc<str>], x: &str) -> u64 {
    v.iter().position(|e| &**e == x).unwrap_or(v.len()) as u64
}

/// `vec_count_below_str(v, x)` — how many strings are below `x` in
/// byte order.
///
/// The rank of a string among the list's, without requiring the list
/// to be sorted or the string to be in it.
#[polydat::polydat_node(category = Comparison)]
fn vec_count_below_str(v: &[Arc<str>], x: &str) -> u64 {
    v.iter().filter(|e| &***e < x).count() as u64
}

/// `vec_intersect_count_str(a, b)` — how many *distinct* strings appear
/// in both lists.
///
/// Distinct, because this answers "how much do these two sets overlap",
/// which a repeated string would otherwise inflate.
#[polydat::polydat_node(category = Comparison)]
fn vec_intersect_count_str(a: &[Arc<str>], b: &[Arc<str>]) -> u64 {
    str_set(a).intersection(&str_set(b)).count() as u64
}

/// `vec_set_eq_str(a, b)` — `true` when both lists hold the same set of
/// strings, whatever their order or repetition.
#[polydat::polydat_node(category = Comparison)]
fn vec_set_eq_str(a: &[Arc<str>], b: &[Arc<str>]) -> bool {
    str_set(a) == str_set(b)
}

/// `vec_eq_str(a, b)` — `true` when both lists have the same length and
/// every pair of strings is equal, in order.
///
/// Order and repetition count, unlike `vec_set_eq_str`. A length
/// mismatch is `false`, never a failure, and two empty lists are equal.
#[polydat::polydat_node(category = Comparison)]
fn vec_eq_str(a: &[Arc<str>], b: &[Arc<str>]) -> bool {
    a == b
}

// ── One name per family, resolved by the list's lane ────────────────

/// The overloaded name of a list family, `vec_len` over `vec_len_i8`
/// through `vec_len_str`, resolved by the lane of its first wire, the
/// list ([`Overload::by_lane`]): a `vec_i32` builds the `i32` form, so
/// a list is read in its own lane and never converted to reach a form.
/// Each form lists its wires; `$rest` gives the wires after the list,
/// `Elem` standing for the lane's element (`i64`, `u64`, `f64`, `bool`
/// or `str`) and `List` for the list's own type. `ordered` names a
/// family that orders elements, which has no `bool` form.
macro_rules! list_overload {
    ($name:literal: $($rest:ident),*) => {
        polydat::inventory::submit! {
            Overload::by_lane(
                $name,
                &[
                    list_overload!(@form $name, u64, VecU64, U64; $($rest),*),
                    list_overload!(@form $name, i8, VecI8, I64; $($rest),*),
                    list_overload!(@form $name, i16, VecI16, I64; $($rest),*),
                    list_overload!(@form $name, i32, VecI32, I64; $($rest),*),
                    list_overload!(@form $name, i64, VecI64, I64; $($rest),*),
                    list_overload!(@form $name, f16, VecF16, F64; $($rest),*),
                    list_overload!(@form $name, f32, VecF32, F64; $($rest),*),
                    list_overload!(@form $name, f64, VecF64, F64; $($rest),*),
                    list_overload!(@form $name, bool, VecBool, Bool; $($rest),*),
                    list_overload!(@form $name, str, VecStr, Str; $($rest),*),
                ],
            )
        }
    };
    // A family that orders elements: every lane but `bool`.
    (ordered $name:literal: $($rest:ident),*) => {
        polydat::inventory::submit! {
            Overload::by_lane(
                $name,
                &[
                    list_overload!(@form $name, u64, VecU64, U64; $($rest),*),
                    list_overload!(@form $name, i8, VecI8, I64; $($rest),*),
                    list_overload!(@form $name, i16, VecI16, I64; $($rest),*),
                    list_overload!(@form $name, i32, VecI32, I64; $($rest),*),
                    list_overload!(@form $name, i64, VecI64, I64; $($rest),*),
                    list_overload!(@form $name, f16, VecF16, F64; $($rest),*),
                    list_overload!(@form $name, f32, VecF32, F64; $($rest),*),
                    list_overload!(@form $name, f64, VecF64, F64; $($rest),*),
                    list_overload!(@form $name, str, VecStr, Str; $($rest),*),
                ],
            )
        }
    };
    (@form $name:literal, $t:ident, $list:ident, $elem:ident; $($rest:ident),*) => {
        OverloadForm::new(
            &[PortType::$list $(, list_overload!(@wire $list, $elem, $rest))*],
            concat!($name, "_", stringify!($t)),
        )
    };
    (@wire $list:ident, $elem:ident, Elem) => { PortType::$elem };
    (@wire $list:ident, $elem:ident, List) => { PortType::$list };
    (@wire $list:ident, $elem:ident, Index) => { PortType::U64 };
}

list_overload!("vec_len":);
list_overload!("vec_at": Index);
list_overload!(ordered "vec_min":);
list_overload!(ordered "vec_max":);
list_overload!("vec_contains": Elem);
list_overload!("vec_position": Elem);
list_overload!(ordered "vec_count_below": Elem);
list_overload!("vec_intersect_count": List);
list_overload!("vec_set_eq": List);
list_overload!("vec_eq": List);

// ── Making a list, and cutting one ──────────────────────────────────

/// The compiled form of `vec_of_<t>`: its elements written into the
/// step's own scratch entry ([`list_of_slot_kit`]), so a list made per
/// cycle allocates nothing on a compiled engine once its entry has held
/// it.
///
/// [`list_of_slot_kit`]: polydat::derive_support::list_of_slot_kit
fn list_of_compiled<N: polydat::ast::PolydatNode>(
    node: &N,
    _wire_types: &[PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledSlotKit {
    polydat::derive_support::list_of_slot_kit(node.meta().outs[0].typ)
}

/// `vec_of_u64(e_1, …, e_n)` — the list of its elements, in order: what
/// a list literal of unsigned integers with an element computed per
/// cycle builds (`[a, b + 1, 3]`, polydat_grammar.md §2.5).
///
/// A list literal of literals only is a constant and builds no node. On
/// a compiled engine the step writes the elements into storage it keeps,
/// and allocates nothing per evaluation after its first; the interpreter
/// allocates the list it hands on.
#[polydat::polydat_node(category = Arithmetic, variadic_min = 1, compiled_slot = list_of_compiled)]
fn vec_of_u64(values: polydat::derive_support::Variadic<'_, u64>) -> Vec<u64> {
    values.to_vec()
}

/// `vec_of_i64(e_1, …, e_n)` — the list of its elements, in order: what
/// a list literal of integers, one of them signed, with an element
/// computed per cycle builds. It allocates as `vec_of_u64` does.
#[polydat::polydat_node(category = Arithmetic, variadic_min = 1, compiled_slot = list_of_compiled)]
fn vec_of_i64(values: polydat::derive_support::Variadic<'_, i64>) -> Vec<i64> {
    values.to_vec()
}

/// `vec_of_f64(e_1, …, e_n)` — the list of its elements, in order: what
/// a list literal with a float among its numbers and an element computed
/// per cycle builds, each integer element widened to `f64` as an
/// operator widens it. It allocates as `vec_of_u64` does.
#[polydat::polydat_node(category = Arithmetic, variadic_min = 1, compiled_slot = list_of_compiled)]
fn vec_of_f64(values: polydat::derive_support::Variadic<'_, f64>) -> Vec<f64> {
    values.to_vec()
}

/// `vec_of_bool(e_1, …, e_n)` — the list of its truth values, in order:
/// what a list literal of `bool`s with an element computed per cycle
/// builds. It allocates as `vec_of_u64` does.
#[polydat::polydat_node(category = Arithmetic, variadic_min = 1, compiled_slot = list_of_compiled)]
fn vec_of_bool(values: polydat::derive_support::Variadic<'_, bool>) -> Vec<bool> {
    values.to_vec()
}

/// `vec_of_str(e_1, …, e_n)` — the list of its strings, in order: what a
/// list literal of strings with an element computed per cycle builds.
///
/// A list of strings holds each as a shared string, so a compiled step
/// makes one per element per evaluation from the bytes it reads, in a
/// list whose storage it keeps.
#[polydat::polydat_node(category = Arithmetic, variadic_min = 1, compiled_slot = list_of_compiled)]
fn vec_of_str(values: &[&str]) -> Vec<Arc<str>> {
    values.iter().map(|s| Arc::from(*s)).collect()
}

/// The compiled form of `vec_slice_<t>`: the elements of the range
/// copied into the step's own scratch entry ([`sub_list_slot_kit`]).
///
/// [`sub_list_slot_kit`]: polydat::derive_support::sub_list_slot_kit
fn slice_compiled<N: polydat::ast::PolydatNode>(
    node: &N,
    _wire_types: &[PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledSlotKit {
    polydat::derive_support::sub_list_slot_kit(
        node.meta().outs[0].typ,
        polydat::derive_support::SubList::Slice,
    )
}

/// The compiled form of `vec_tail_<t>`, as [`slice_compiled`] is of a
/// slice.
fn tail_compiled<N: polydat::ast::PolydatNode>(
    node: &N,
    _wire_types: &[PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledSlotKit {
    polydat::derive_support::sub_list_slot_kit(
        node.meta().outs[0].typ,
        polydat::derive_support::SubList::Tail,
    )
}

/// The interpreter's sub-list over the list it reads, a view of the
/// list's own storage (`SliceArc::slice`): no element is copied and
/// nothing is allocated. A list or a bound carried otherwise takes the
/// node's plain evaluation, which copies.
fn borrow_sub_list<N: polydat::ast::PolydatNode>(
    range: polydat::derive_support::SubList,
    node: &N,
    inputs: &[polydat::ast::Value],
    outputs: &mut [polydat::ast::Value],
) {
    use polydat::ast::Value;
    let mut args = [0u64; 2];
    for (arg, input) in args.iter_mut().zip(&inputs[1..]) {
        let Value::U64(n) = input else {
            return node.eval(inputs, outputs);
        };
        *arg = *n;
    }
    macro_rules! cut {
        ($($variant:ident),+) => {
            match &inputs[0] {
                $(Value::$variant(list) => {
                    let (lo, hi) = range.bounds(list.len(), &args);
                    Value::$variant(list.slice(lo, hi))
                })+
                _ => return node.eval(inputs, outputs),
            }
        };
    }
    outputs[0] = cut!(
        VecU64, VecI8, VecI16, VecI32, VecI64, VecF16, VecF32, VecF64, VecBool, VecStr
    );
}

/// `vec_slice_<t>`'s state on the interpreter: none, and an evaluation
/// that answers a view of its list ([`borrow_sub_list`]).
mod slice_state {
    use polydat::ast::{PolydatNode, ScratchBuf, ScratchElem, Value};

    pub(super) fn layout<N>(_node: &N) -> Vec<ScratchElem> {
        Vec::new()
    }

    pub(super) fn eval<N: PolydatNode>(
        node: &N,
        _scratch: &mut [ScratchBuf],
        inputs: &[Value],
        outputs: &mut [Value],
    ) {
        super::borrow_sub_list(
            polydat::derive_support::SubList::Slice,
            node,
            inputs,
            outputs,
        );
    }
}

/// `vec_tail_<t>`'s state on the interpreter, as [`slice_state`] is a
/// slice's.
mod tail_state {
    use polydat::ast::{PolydatNode, ScratchBuf, ScratchElem, Value};

    pub(super) fn layout<N>(_node: &N) -> Vec<ScratchElem> {
        Vec::new()
    }

    pub(super) fn eval<N: PolydatNode>(
        node: &N,
        _scratch: &mut [ScratchBuf],
        inputs: &[Value],
        outputs: &mut [Value],
    ) {
        super::borrow_sub_list(
            polydat::derive_support::SubList::Tail,
            node,
            inputs,
            outputs,
        );
    }
}

/// The sub-list and last-element nodes of each carrier `$t`, whose
/// elements are `$elem` and read as `$wide` (named `$shown`), `$read`
/// making one of the other.
macro_rules! sub_list_nodes {
    ($($t:ident: $elem:ty => $wide:ty as $shown:literal, $read:expr);+ $(;)?) => { paste::paste! { $(
        #[doc = "`vec_slice_" $t "(v, lo, hi)` — the elements of `v` at positions `lo` up to, not including, `hi`: what `v[lo..hi]` builds."]
        ///
        /// The positions are those of the range the list has: `hi` past
        /// the end is the end, and a range that starts at or past its end
        /// is empty. So a slice always exists, and `vec_len` of it says
        /// how many of its positions the list had; an element that does
        /// not exist is `None` (`vec_at`). On the interpreter the slice
        /// is a view of the list's storage, copying nothing; on a
        /// compiled engine the step copies the elements into storage it
        /// keeps, and allocates nothing once it has held its longest
        /// slice.
        #[polydat::polydat_node(
            category = Arithmetic,
            state = slice_state,
            compiled_slot = slice_compiled
        )]
        fn [<vec_slice_ $t>](v: &[$elem], lo: u64, hi: u64) -> Vec<$elem> {
            let (lo, hi) = polydat::derive_support::slice_bounds(v.len(), lo, hi);
            v[lo..hi].to_vec()
        }

        #[doc = "`vec_tail_" $t "(v, n)` — the last `n` elements of `v`, oldest first, or all of them when it holds fewer."]
        ///
        /// The trailing window of a list of samples a host appends to,
        /// as `stability_profile` takes a scale's window; `vec_len` of
        /// it says how many the list had. It borrows on the interpreter
        /// and copies on a compiled engine, as `vec_slice` does.
        #[polydat::polydat_node(
            category = Arithmetic,
            state = tail_state,
            compiled_slot = tail_compiled
        )]
        fn [<vec_tail_ $t>](v: &[$elem], n: u64) -> Vec<$elem> {
            let (lo, hi) = polydat::derive_support::tail_bounds(v.len(), n);
            v[lo..hi].to_vec()
        }

        #[doc = "`vec_last_" $t "(v)` — the last element of `v`, as an `" $shown "`, or `None` for an empty list, which has none."]
        ///
        /// The newest of a list of samples a host appends to: what
        /// `vec_at(v, vec_len(v) - 1)` reads, without the `u64`
        /// subtraction that wraps for an empty list.
        #[polydat::polydat_node(category = Arithmetic)]
        fn [<vec_last_ $t>](v: &[$elem]) -> Option<$wide> {
            v.last().map($read)
        }
    )+ } };
}

sub_list_nodes! {
    u64: u64 => u64 as "u64", |e: &u64| *e;
    i8: i8 => i64 as "i64", |e: &i8| e.wide();
    i16: i16 => i64 as "i64", |e: &i16| e.wide();
    i32: i32 => i64 as "i64", |e: &i32| e.wide();
    i64: i64 => i64 as "i64", |e: &i64| *e;
    f16: f16 => f64 as "f64", |e: &f16| e.wide();
    f32: f32 => f64 as "f64", |e: &f32| e.wide();
    f64: f64 => f64 as "f64", |e: &f64| *e;
    bool: bool => bool as "bool", |e: &bool| *e;
}

// The forms over a list of strings, written out: the node attribute
// reads a list of strings from the type as written, `&[Arc<str>]`.

/// `vec_slice_str(v, lo, hi)` — the strings of `v` at positions `lo` up
/// to, not including, `hi`: what `v[lo..hi]` builds over a list of
/// strings.
///
/// The positions are those of the range the list has, as for every
/// carrier. Each string is shared with the list, never copied.
#[polydat::polydat_node(
    category = Arithmetic,
    state = slice_state,
    compiled_slot = slice_compiled
)]
fn vec_slice_str(v: &[Arc<str>], lo: u64, hi: u64) -> Vec<Arc<str>> {
    let (lo, hi) = polydat::derive_support::slice_bounds(v.len(), lo, hi);
    v[lo..hi].to_vec()
}

/// `vec_tail_str(v, n)` — the last `n` strings of `v`, or all of them
/// when it holds fewer, each shared with the list.
#[polydat::polydat_node(
    category = Arithmetic,
    state = tail_state,
    compiled_slot = tail_compiled
)]
fn vec_tail_str(v: &[Arc<str>], n: u64) -> Vec<Arc<str>> {
    let (lo, hi) = polydat::derive_support::tail_bounds(v.len(), n);
    v[lo..hi].to_vec()
}

/// `vec_last_str(v)` — the last string of `v`, shared with the list, or
/// `None` for an empty list, which has none.
#[polydat::polydat_node(category = Arithmetic)]
fn vec_last_str(v: &[Arc<str>]) -> Option<Arc<str>> {
    v.last().cloned()
}

list_overload!("vec_slice": Index, Index);
list_overload!("vec_tail": Index);
list_overload!("vec_last":);

// ── Reading a list from text ────────────────────────────────────────

/// `str_to_vec_i32(s)` — a JSON array of integers as a `vec_i32` wire.
///
/// The public name for a parse the crate already performed internally
/// at the boundary: a host holding a list as text — a column it
/// selected, a facet it loaded, a literal in a workload — gets it onto
/// a wire the list operations read. The assembler does not insert this
/// between a `str` wire and a list port on its own, because text to a
/// typed vector can fail on its input and it only inserts conversions
/// that cannot ([Type System](type_system.md) §3); naming it, or
/// writing `s as vec_i32`, is the caller saying it accepts that.
///
/// Fails by name on anything that is not a JSON array of integers in
/// range, rather than skipping the element: a list silently short one
/// entry is a wrong count everywhere downstream.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_i32(s: &str) -> Vec<i32> {
    parse_int_array("str_to_vec_i32", s)
        .into_iter()
        .map(|n| {
            i32::try_from(n).unwrap_or_else(|_| {
                panic!(
                    "str_to_vec_i32: element {n} is outside i32 [{}, {}]",
                    i32::MIN,
                    i32::MAX
                )
            })
        })
        .collect()
}

/// `str_to_vec_i64(s)` — a JSON array of integers as a `vec_i64` wire.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_i64(s: &str) -> Vec<i64> {
    parse_int_array("str_to_vec_i64", s)
}

/// `str_to_vec_u64(s)` — a JSON array of non-negative integers as a
/// `vec_u64` wire. Fails by name on anything that is not a JSON array
/// of integers in `u64`, a negative one included.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_u64(s: &str) -> Vec<u64> {
    parse_array("str_to_vec_u64", s, |j| j.as_u64(), "an integer in u64")
}

/// `str_to_vec_bool(s)` — a JSON array of `true` and `false` as a
/// `vec_bool` wire, the text a `vec_bool` is written as. Fails by name
/// on anything that is not a JSON array of bools: a `0` or a `"true"`
/// is a mistake in the text, not a verdict.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_bool(s: &str) -> Vec<bool> {
    parse_array("str_to_vec_bool", s, |j| j.as_bool(), "a bool")
}

/// The shared parse of a JSON array whose every element `elem` reads,
/// or a failure naming the node, the text, and the element that is not
/// `what`.
fn parse_array<T>(
    node: &str,
    s: &str,
    elem: impl Fn(&serde_json::Value) -> Option<T>,
    what: &str,
) -> Vec<T> {
    let raw = s.trim();
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .unwrap_or_else(|e| panic!("{node}: cannot parse {raw:?} as a JSON array: {e}"));
    let arr = parsed
        .as_array()
        .unwrap_or_else(|| panic!("{node}: parsed JSON is not an array: {raw:?}"));
    arr.iter()
        .map(|j| elem(j).unwrap_or_else(|| panic!("{node}: element {j} is not {what} in {raw:?}")))
        .collect()
}

/// `str_to_vec_f64(s)` — a JSON array of numbers as a `vec_f64` wire,
/// such as a window of samples for `is_stable`. Fails by name on
/// anything that is not a JSON array of numbers.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_f64(s: &str) -> Vec<f64> {
    parse_float_array("str_to_vec_f64", s)
}

/// `str_to_vec_f32(s)` — a JSON array of numbers as a `vec_f32` wire,
/// the carrier of embeddings and of stored neighbor distances. Each
/// element is the f32 nearest the f64 its text parses as. Fails by
/// name on anything that is not a JSON array of numbers, and on a
/// number too large for an f32, rather than storing an infinity.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_f32(s: &str) -> Vec<f32> {
    parse_float_array("str_to_vec_f32", s)
        .into_iter()
        .map(|x| {
            let narrowed = x as f32;
            if narrowed.is_infinite() {
                panic!("str_to_vec_f32: element {x:?} is outside the f32 range");
            }
            narrowed
        })
        .collect()
}

/// `str_to_vec_str(s)` — a JSON array of strings as a `vec_str` wire:
/// `["a", "b c"]`, a bracketed list of double-quoted strings, whose
/// escapes are JSON's.
///
/// The text form every `str_to_vec_<t>` reads, with strings for
/// elements, and the text a `vec_str` is written as (its display form
/// and `__vec_str_to_str`), so a list written as text reads back as the
/// same list. Fails by name on anything that is not a JSON array of
/// strings, rather than skipping or stringifying an element: a number
/// in a list of names is a mistake in the text, not a name.
#[polydat::polydat_node(category = Conversions)]
fn str_to_vec_str(s: &str) -> Vec<Arc<str>> {
    parse_str_array("str_to_vec_str", s)
}

/// The shared parse of a list of strings: a JSON array of strings, or a
/// failure naming the node, the text, and what was wrong with it.
fn parse_str_array(node: &str, s: &str) -> Vec<Arc<str>> {
    let raw = s.trim();
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .unwrap_or_else(|e| panic!("{node}: cannot parse {raw:?} as a JSON array: {e}"));
    let arr = parsed
        .as_array()
        .unwrap_or_else(|| panic!("{node}: parsed JSON is not an array: {raw:?}"));
    arr.iter()
        .map(|j| {
            j.as_str()
                .map(Arc::from)
                .unwrap_or_else(|| panic!("{node}: element {j} is not a string in {raw:?}"))
        })
        .collect()
}

/// The shared parse of the float forms: a JSON array of numbers, or a
/// failure naming the node, the text, and what was wrong with it.
fn parse_float_array(node: &str, s: &str) -> Vec<f64> {
    let raw = s.trim();
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .unwrap_or_else(|e| panic!("{node}: cannot parse {raw:?} as a JSON array: {e}"));
    let arr = parsed
        .as_array()
        .unwrap_or_else(|| panic!("{node}: parsed JSON is not an array: {raw:?}"));
    arr.iter()
        .map(|j| {
            j.as_f64()
                .unwrap_or_else(|| panic!("{node}: element {j} is not a number in {raw:?}"))
        })
        .collect()
}

/// The shared parse: a JSON array of integers, or a failure naming the
/// node, the text, and what was wrong with it.
fn parse_int_array(node: &str, s: &str) -> Vec<i64> {
    let raw = s.trim();
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .unwrap_or_else(|e| panic!("{node}: cannot parse {raw:?} as a JSON array: {e}"));
    let arr = parsed
        .as_array()
        .unwrap_or_else(|| panic!("{node}: parsed JSON is not an array: {raw:?}"));
    arr.iter()
        .map(|j| {
            j.as_i64()
                .unwrap_or_else(|| panic!("{node}: element {j} is not an integer in {raw:?}"))
        })
        .collect()
}

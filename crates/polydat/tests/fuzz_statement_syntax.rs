// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Fuzz coverage for the statement language 0.15.0 added
//! (polydat_grammar.md §8, §15.1, §15.2, §21; type_system.md §8–9;
//! module_system.md §4.1, §8; comprehension_forms.md §9.5.5).
//!
//! A program is assembled from one form of each of six groups, every
//! form reading a planned operand, so that the forms meet one another
//! in one scope:
//!
//! - [`RECORDS`]: a record binding (`p := multi_output(…)`), `p.m`,
//!   `f(…).m`, `(…).m` and `p.a.b`, destructuring of a call, a binding
//!   and an `if`, `if` over records, record types written out and
//!   named by `type`, record module parameters and outputs, a module
//!   with no parameters, and a `shared` record;
//! - [`FUNCTIONS`]: function parameters `fn(T, …) -> T` and
//!   `fn(...) -> T`, a module and a library node passed by name,
//!   partial application with holes by name and by position, hole
//!   aliases `_ as name`, a `type` alias of a function type, a function
//!   passed on, a function answering a record, a hole over a node's
//!   wire beside its filled constant, a variadic node by name (to a
//!   fixed type and to `fn(...) -> T`, passed on) and with holes, a
//!   function of no parameters (`fn() -> T`), and a hole on a node's
//!   constant filled by a literal, a late constant and a fold's step;
//! - [`FOLDS`]: `fold(source, step, init [, map: f])` with a user step
//!   and a library one, over a `for` expression, a producer and a
//!   product, a record accumulator, `None` skipped, elements filled by
//!   name, alias and position, every stdlib reducer (`sum_of`,
//!   `mean_of`, `variance_of`, `count_of`, `min_of`, `max_of`,
//!   `ewma_of`, `any_of`, `all_of`, Welford's and Kahan's steps), a
//!   module parameter of the comprehension type `for`, folds over
//!   zipped list wires, a record's members and a list literal beside
//!   them, folds whose source reads a placeholder inside an expression
//!   beside a bare name, a slice with bare bounds and a composed name,
//!   folds whose predicate reads a record member's placeholder,
//!   and a fold and the reducers, over a `for` ending in a
//!   `where` or an order, as the operand of a binary and a unary
//!   operator, under a cast and a member access, as a call's argument
//!   and as a list's element, each against its value written out;
//! - [`STREAMS`]: stream inputs (`extern x: stream(T, keep: N)`, of
//!   one value and of records), which the harness appends to before
//!   each cycle's reads, and the folds over them (carried_folds.md
//!   §3): a growing carry by a library step and through a reducer with
//!   the short form of its map, a sliding window refolded and carried
//!   by its inverse, segments split by count, by the data, by the
//!   accumulator and over a zip of two streams, a product stream with
//!   its count and open segment, a cascade over a product stream, a
//!   stream of records split on one member and accumulating another,
//!   the short form of a function argument on a fold over a range, and
//!   against their short forms a split by name over a stream of records,
//!   a split and a map by name over a tuple clause, a module whose
//!   output is a stream, and a stdlib `*_segments` call;
//! - [`LATES`]: constants fixed at initialization: an `extern`
//!   captured by a `const` feeding a node's constant parameter,
//!   directly, through an expression, through a partial application
//!   and through a fold's map, read as a value too, and a `for`
//!   element feeding one;
//! - [`LISTS`]: `vec_u64` and `vec_bool` list literals and externs and
//!   their families and reductions, list literals of values computed
//!   per cycle of every kind, the postfix index over a list, a member
//!   and a literal, every slice form, `vec_tail` and `vec_last`;
//! - [`PREDICATES`]: the predicate rule (`is_…` and `has_…` answer
//!   `bool`, read bare, negated, as a condition and combined),
//!   `stability` and its `stable` member, `stability_profile` with and
//!   without a reducer function, and `true`/`false` literals.
//!
//! Every program also holds the keywords `type` and `fn` and, in its
//! holes, the reserved `_`. Invariants, for every program:
//!
//! - **Round trip.** The program parses, and the pretty-printer's text
//!   parses to the same tree (compared with spans dropped), and prints
//!   to itself.
//! - **One answer.** The program builds on the interpreter with no
//!   cones, the oracle, and on every engine in every provenance mode
//!   ([`engines`]); each answers the same output names and the same
//!   values over five cycles, the traversals' included. Pure native
//!   carries no `None`, so it is left out of a program one of whose
//!   forms says a value may be `None` that a step other than `has_value`
//!   and `default_or` may read ([`Form::may_be_none`]), and held to the
//!   oracle on every other, a form whose `None` only those read
//!   ([`Form::read_by_presence`]) among them, where a refusal of a
//!   `None` is a finding; so is an output the oracle answers `None` in a
//!   program no form of which says it may. No record member a host sees
//!   belongs to a record the compiler named for a nested value
//!   (`k__anon_2.sum`).
//! - **Written out.** Where a form has a hand-inlined equivalent
//!   ([`Form::inlined`]), the program with the form replaced by it
//!   answers the same values on the outputs it names.
//! - **One refusal.** The combination's refused statement
//!   ([`REFUSALS`]: a hole outside a function position, a duplicate
//!   hole, an unknown member, a record used as a scalar, a list read
//!   from an extern a host may set, a per-cycle value into a constant
//!   parameter or a constant a hole left open, a fold filling an open
//!   constant, a hole on a list constant, a variadic node's answer
//!   that does not reach its type's, a function of no parameters
//!   against one of some, and the
//!   other refusals of the new forms), appended to the program, is
//!   refused by every engine with the same sentence, which holds the
//!   refusal's text, never names an internal node (`__`) and never
//!   shows a Rust form ([`rust_form`]).
//! - **No panic.** No stage panics, on the program, its refusal and a
//!   mutant of it, and every error of the mutant is a sentence.
//!
//! The `#[ignore]`d `superfuzz_statement_syntax` runs the covering set
//! of `common::superfuzz` over the dimensions of [`dimensions`]
//! ([`space`]): every pair of forms of two groups (and of the operand,
//! layout, scope and refusal), the triples of the groups marked as
//! interacting, and a neighbour of each sole cover.
//! `SUPERFUZZ_FOCUS=stream=<a new form's name>` runs one new form
//! against all of that, and `SUPERFUZZ_MODE=deep` adds random
//! combinations; `FUZZ_SEED` is the base seed and `SUPERFUZZ_SEEDS`
//! the seeds per combination. The quick tests below
//! hold each form and each refusal to the same checks on the
//! interpreter, so a table entry the compiler does not take fails in
//! the normal suite.

use polydat::ast::Value;
use polydat::dsl::ast::PolydatFile;
use polydat::dsl::pprint::pp_file;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
}

/// One form of a group: its text, with `@X@` for the planned operand
/// (a `u64` expression, written parenthesized) and `@N@` for a small
/// number the seed picks, and a hand-inlined equivalent where one is
/// written: the text that replaces the form, and the outputs both must
/// answer alike. A form whose values may be `None` says so
/// ([`Form::may_be_none`]).
struct Form {
    name: &'static str,
    text: &'static str,
    inlined: Option<(&'static str, &'static [&'static str])>,
    /// Whether a value the form computes may be `None`, shown by an
    /// output or not: a program holding it is not compared on pure
    /// native, which carries no `None` (engines.md §3.3), unless
    /// `presence` says only `has_value` and `default_or` read it.
    none: bool,
    /// Whether every `None` the form makes is read only by `has_value`,
    /// or `default_or` as its value, which pure native answers from the
    /// step's presence slot (engines.md §3.3): a program holding it is
    /// compared on pure native too.
    presence: bool,
}

const fn form(name: &'static str, text: &'static str) -> Form {
    Form {
        name,
        text,
        inlined: None,
        none: false,
        presence: false,
    }
}

impl Form {
    /// The form, one of whose values may be `None`.
    const fn may_be_none(mut self) -> Self {
        self.none = true;
        self
    }

    /// The form, one of whose values may be `None` and is read only by
    /// `has_value`, or by `default_or` as its value.
    const fn read_by_presence(mut self) -> Self {
        self.none = true;
        self.presence = true;
        self
    }
}

const fn inlined(
    name: &'static str,
    text: &'static str,
    by_hand: &'static str,
    outputs: &'static [&'static str],
) -> Form {
    Form {
        name,
        text,
        inlined: Some((by_hand, outputs)),
        none: false,
        presence: false,
    }
}

/// The record forms (type_system.md §8, module_system.md §4.1).
const RECORDS: &[Form] = &[
    inlined(
        "a record binding and its members",
        "r_p := date_components(@X@ * 3600000)\nr_h := r_p.hour + r_p.day\n",
        "r_h := @X@ % 24 + 1 + @X@ / 24\n",
        &["r_h"],
    ),
    inlined(
        "a member of a call",
        "r_h := date_components(@X@ * 3600000).hour\n",
        "r_h := @X@ % 24\n",
        &["r_h"],
    ),
    inlined(
        "a member of a parenthesized record",
        "r_h := (date_components(@X@ * 3600000)).hour + 0\n",
        "r_h := @X@ % 24\n",
        &["r_h"],
    ),
    inlined(
        "nested records through named types, module record parameters and outputs",
        "type RDate := {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}\n\
         type RPair := {d: RDate, tag: u64}\n\
         r_pair(d: RDate, tag: u64) -> (d: RDate, tag: u64) := {\n    d := d\n    tag := tag\n}\n\
         r_id(p: RPair) -> (p: RPair) := {\n    p := p\n}\n\
         r_q := r_pair(date_components(@X@ * 3600000), @N@)\n\
         r_h := r_q.d.hour\n\
         r_t := r_id(r_pair(date_components(@X@ * 3600000), 9)).d.day + r_id(r_q).tag\n",
        "r_h := @X@ % 24\nr_t := 1 + @X@ / 24 + @N@\n",
        &["r_h", "r_t"],
    ),
    inlined(
        "destructuring a call and a binding",
        "(r_y, r_m) := date_components(@X@ * 86400000)\n\
         r_p := date_components(@X@ * 3600000)\n\
         (r_a, r_b, r_c) := r_p\n",
        "r_y := 1970\nr_m := 1\nr_a := 1970\nr_b := 1\nr_c := 1 + @X@ / 24\n",
        &["r_y", "r_m", "r_a", "r_b", "r_c"],
    ),
    form(
        "an `if` over records, called and as a block, destructured",
        "r_a := date_components(86400000 * 40)\n\
         r_b := date_components(@X@ * 3600000)\n\
         r_q := if(@X@ > 2, r_a, r_b)\n\
         (r_qy, r_qm, r_qd) := if 1 < @X@ { r_a } else { r_b }\n",
    ),
    inlined(
        "a record accumulator through modules and a `type`",
        "type RW := {n: u64, mean: f64, m2: f64}\n\
         r_triple(n: u64, mean: f64, m2: f64) -> (n: u64, mean: f64, m2: f64) := {\n    n := n\n    mean := mean\n    m2 := m2\n}\n\
         r_start(seed: f64) -> (w: RW) := {\n    w := r_triple(0, seed, seed)\n}\n\
         r_step(w: RW, x: f64) -> (w: {n: u64, mean: f64, m2: f64}) := {\n    n := w.n + 1\n    d := x - w.mean\n    mean := w.mean + d / (n as f64)\n    w := r_triple(n, mean, w.m2 + d * (x - mean))\n}\n\
         r_s := r_step(r_step(r_start(0.0), (@X@) as f64), 4.0)\n\
         r_var := r_s.m2 / ((r_s.n - 1) as f64)\n",
        "r_x := (@X@) as f64\nr_m := (r_x + 4.0) / 2.0\nr_var := (r_x - r_m) * (r_x - r_m) * 2.0\n",
        &["r_var"],
    ),
    form(
        "a `shared` record",
        "extern r_xs: vec_f64 = \"[1.0, 1.1, 0.9, 1.0]\"\n\
         shared r_w: {level: f64, stable: bool} := stability(r_xs, 0.1, 2)\n\
         r_up := r_w.level + (@X@) as f64\n",
    ),
    inlined(
        "a module with no parameters answering a record",
        "r_c() -> (a: u64, b: u64) := {\n    a := 1\n    b := @N@\n}\n\
         r_v := r_c().a + @X@\n\
         (r_a, r_b) := r_c()\n",
        "r_v := 1 + @X@\nr_a := 1\nr_b := @N@\n",
        &["r_v", "r_a", "r_b"],
    ),
    inlined(
        "structural `type` aliases",
        "type RA := {x: u64, y: u64}\ntype RB := {x: u64, y: u64}\n\
         r_both(x: u64, y: u64) -> (x: u64, y: u64) := {\n    x := x\n    y := y\n}\n\
         r_swap(p: RA) -> (o: RB) := {\n    o := r_both(p.y, p.x)\n}\n\
         r_r := r_swap(r_swap(r_both(@X@, @N@)))\n\
         r_x := r_r.x\n",
        "r_x := @X@\n",
        &["r_x"],
    ),
];

/// The module every function form calls through.
const FN_HEAD: &str = "f_twice(f: fn(f64) -> f64, x: f64) -> (y: f64) := {\n    y := f(f(x))\n}\n\
    f_scale(k: f64, x: f64) -> (y: f64) := { y := k * x }\n\
    f_v := (@X@) as f64\n";

/// The function-parameter forms (module_system.md §8, type_system.md
/// §9), each after [`FN_HEAD`].
const FUNCTIONS: &[Form] = &[
    inlined(
        "a module by name",
        "f_half(x: f64) -> (y: f64) := { y := x * 0.5 }\nf_o := f_twice(f_half, f_v)\n",
        "f_o := (f_v * 0.5) * 0.5\n",
        &["f_o"],
    ),
    inlined(
        "a library node by name",
        "f_o := f_twice(f64_neg, f_v)\n",
        "f_o := f64_neg(f64_neg(f_v))\n",
        &["f_o"],
    ),
    inlined(
        "a partial application by name",
        "f_o := f_twice(f_scale(k: 1.5, x: _), f_v)\n",
        "f_o := 1.5 * (1.5 * f_v)\n",
        &["f_o"],
    ),
    inlined(
        "a partial application by position",
        "f_o := f_twice(f_scale(1.5, _), f_v)\n",
        "f_o := 1.5 * (1.5 * f_v)\n",
        &["f_o"],
    ),
    inlined(
        "a partial application of a library node",
        "f_o := f_twice(f64_add(a: 0.25, b: _), f_v)\n",
        "f_o := 0.25 + (0.25 + f_v)\n",
        &["f_o"],
    ),
    inlined(
        "hole aliases and a function `type`",
        "type FPick := fn(f64, f64) -> f64\n\
         f_by(step: FPick, a: f64, b: f64) -> (y: f64) := {\n    y := step(weight: b, extrema: a)\n}\n\
         f_mix(lo: f64, hi: f64, w: f64) -> (y: f64) := { y := lo + w * (hi - lo) }\n\
         f_o := f_by(f_mix(lo: _ as extrema, hi: 10.0, w: _ as weight), f_v, 0.25)\n",
        "f_o := f_v + 0.25 * (10.0 - f_v)\n",
        &["f_o"],
    ),
    inlined(
        "a function passed on",
        "f_quad(g: fn(f64) -> f64, x: f64) -> (y: f64) := {\n    y := f_twice(g, f_twice(f: g, x: x))\n}\n\
         f_o := f_quad(f_scale(k: 2.0, x: _), f_v)\n\
         f_n := f_twice(f_twice(f: f_scale(k: 3.0, x: _), x: _), f_v)\n",
        "f_o := 2.0 * (2.0 * (2.0 * (2.0 * f_v)))\nf_n := 3.0 * (3.0 * (3.0 * (3.0 * f_v)))\n",
        &["f_o", "f_n"],
    ),
    inlined(
        "a function answering a record",
        "type FStep := {jump: f64, up: bool}\n\
         f_probe(f: fn(f64) -> FStep, x: f64) -> (y: f64, up: bool) := {\n    s := f(x)\n    y := s.jump + f(x).jump\n    up := s.up\n}\n\
         f_step(base: f64, x: f64) -> (jump: f64, up: bool) := {\n    jump := x - base\n    up := x > base\n}\n\
         (f_y, f_up) := f_probe(f_step(base: 2.0, x: _), f_v)\n",
        "f_y := (f_v - 2.0) + (f_v - 2.0)\nf_up := f_v > 2.0\n",
        &["f_y", "f_up"],
    ),
    inlined(
        "a hole over a node's wire beside its filled constant",
        "f_ap(f: fn(u64) -> u64, x: u64) -> (y: u64) := { y := f(x) }\nf_o := f_ap(hash_range(_, 100), @X@)\n",
        "f_o := hash_range(@X@, 100)\n",
        &["f_o"],
    ),
    inlined(
        "a variadic node by name, to a fixed type and to `fn(...) -> T`, and with holes",
        "f_two(f: fn(f64, f64) -> f64, a: f64, b: f64) -> (y: f64) := { y := f(a, b) }\n\
         f_any(f: fn(...) -> f64, a: f64) -> (y: f64) := { y := f(a, 1.5, a) }\n\
         f_fmt(f: fn(...) -> str, x: u64) -> (s: str) := { s := f(\"{}:{}\", x, @N@) }\n\
         f_on(g: fn(...) -> f64, a: f64) -> (y: f64) := { y := f_two(g, a, 0.5) }\n\
         f_o := f_two(sum, f_v, 2.0) + f_any(max, f_v) + f_two(min(_, _), f_v, 0.5) + f_on(sum, f_v)\n\
         f_s := f_fmt(printf, @X@)\n",
        "f_o := sum(f_v, 2.0) + max(f_v, 1.5, f_v) + min(f_v, 0.5) + sum(f_v, 0.5)\n\
         f_s := printf(\"{}:{}\", @X@, @N@)\n",
        &["f_o", "f_s"],
    ),
    inlined(
        "a function of no parameters, a module and `welford_init`",
        "type FMake := fn() -> f64\n\
         f_call(g: FMake, x: f64) -> (y: f64) := { y := g() * x }\n\
         f_c() -> (c: f64) := { c := 2.5 }\n\
         f_w(g: fn() -> Welford, x: f64) -> (m: f64) := { m := welford_step(g(), x).mean }\n\
         f_o := f_call(f_c, f_v)\n\
         f_m := f_w(welford_init, f_v)\n",
        "f_o := 2.5 * f_v\nf_m := f_v\n",
        &["f_o", "f_m"],
    ),
    inlined(
        "a hole on a node's constant, filled by a literal, a late constant and a fold's step",
        "extern f_len: u64 = 50\nconst f_n := f_len\n\
         f_ap2(f: fn(u64, u64) -> u64, x: u64, k: u64) -> (y: u64) := { y := f(x, k) }\n\
         f_mixk(f: fn(u64, u64) -> u64, acc: u64, i: u64) -> (y: u64) := { y := acc + f(i, 100) }\n\
         f_o := f_ap2(hash_range(_, _), @X@, 1@N@)\n\
         f_l := f_ap2(hash_range(_, _), @X@, f_n)\n\
         f_g := fold(for i in 0..@N@, f_mixk(hash_range(_, _), _, _), @X@)\n",
        "extern f_len: u64 = 50\nconst f_n := f_len\n\
         f_hm(acc: u64, i: u64) -> (y: u64) := { y := acc + hash_range(i, 100) }\n\
         f_o := hash_range(@X@, 1@N@)\n\
         f_l := hash_range(@X@, f_n)\n\
         f_g := fold(for i in 0..@N@, f_hm, @X@)\n",
        &["f_o", "f_l", "f_g"],
    ),
    form(
        "a variadic function type over a reducer",
        "f_avg(f: fn(...) -> f64, n: u64) -> (m: f64) := {\n    m := mean_of(for i in 0..{n}, map: f)\n}\n\
         f_sq(i: u64) -> (y: f64) := { y := to_f64(i * i) }\n\
         f_cut(i: u64, k: f64) -> (y: f64) := { y := to_f64(i) * k }\n\
         f_o := f_avg(f_sq, @N@)\n\
         f_n := f_avg(f_cut(_, f_v), @N@)\n",
    ),
];

/// The sample the fold forms map a position to.
const FOLD_HEAD: &str = "extern fo_n: u64 = @N@\n\
    fo_sample(i: u64) -> (x: f64) := {\n    x := to_f64((i * 37 + 11) % 101) / 7.0\n}\n";

/// The fold forms (comprehension_forms.md §9.5.5), each after
/// [`FOLD_HEAD`].
const FOLDS: &[Form] = &[
    form(
        "a fold with a library step and a map filled from the scope",
        "fo_w(i: u64, k: f64, c: u64) -> (x: f64) := {\n    x := to_f64(i) * k + to_f64(c)\n}\n\
         fo_s := fold(for i in 0..{fo_n}, f64_add(_, _), 0.0, map: fo_w(i: _, k: 0.5, c: @X@))\n",
    ),
    form(
        "sum_of",
        "fo_r := sum_of(for i in 0..{fo_n}, map: fo_sample) + (@X@) as f64\n",
    ),
    form(
        "mean_of",
        "fo_r := mean_of(for i in 0..{fo_n}, map: fo_sample)\n",
    ),
    form(
        "variance_of",
        "fo_r := variance_of(for i in 0..{fo_n}, map: fo_sample)\n",
    )
    // The variance of one sample divides by none: `None`.
    .may_be_none(),
    form(
        "count_of",
        "fo_r := count_of(for i in 0..{fo_n}, map: fo_sample) + @X@\n",
    ),
    form(
        "min_of",
        "fo_r := min_of(for i in 0..{fo_n}, map: fo_sample)\n",
    ),
    form(
        "max_of",
        "fo_r := max_of(for i in 0..{fo_n}, map: fo_sample)\n",
    ),
    form(
        "ewma_of",
        "fo_r := ewma_of(0.25, for i in 0..{fo_n}, map: fo_sample)\n",
    ),
    form(
        "Welford's step",
        "fo_w := fold(for i in 0..{fo_n}, welford_step, welford(0, 0.0, 0.0), map: fo_sample)\n\
         fo_m := fo_w.mean + fo_w.m2\n",
    ),
    form(
        "Kahan's step",
        "fo_k := fold(for i in 0..{fo_n}, kahan_step, kahan(0.0, 0.0), map: fo_sample)\n\
         fo_s := fo_k.sum\n",
    ),
    form(
        "a record accumulator, bound, destructured and read by member",
        "type FoSpan := {lo: f64, hi: f64}\n\
         type FoStats := {span: FoSpan, n: u64}\n\
         fo_span(lo: f64, hi: f64) -> (lo: f64, hi: f64) := {\n    lo := lo\n    hi := hi\n}\n\
         fo_stats(span: FoSpan, n: u64) -> (span: FoSpan, n: u64) := {\n    span := span\n    n := n\n}\n\
         fo_obs(s: FoStats, x: f64) -> (s: FoStats) := {\n    s := fo_stats(fo_span(min(s.span.lo, x), max(s.span.hi, x)), s.n + 1)\n}\n\
         fo_r := fold(for i in 0..{fo_n}, fo_obs, fo_stats(fo_span(1000.0, -1000.0), @X@), map: fo_sample)\n\
         fo_width := fo_r.span.hi - fo_r.span.lo\n\
         (fo_sp, fo_count) := fold(for i in 0..{fo_n}, fo_obs, fo_stats(fo_span(1000.0, -1000.0), 0), map: fo_sample)\n\
         fo_low := fold(for i in 0..{fo_n}, fo_obs, fo_stats(fo_span(1000.0, -1000.0), 0), map: fo_sample).span.lo\n",
    ),
    form(
        "a step that receives `None`, and reducers that skip it",
        "fo_even(i: u64) -> (x: f64) := {\n    x := value_if(i % 2 == 0, to_f64(i))\n}\n\
         fo_miss(m: u64, x: f64) -> (m: u64) := {\n    m := if(has_value(x), m, m + 1)\n}\n\
         fo_nones := fold(for i in 0..{fo_n}, fo_miss, @X@, map: fo_even)\n\
         fo_count := count_of(for i in 0..{fo_n}, map: fo_even)\n\
         fo_sum := sum_of(for i in 0..{fo_n}, map: fo_even)\n",
    )
    .may_be_none(),
    form(
        "a fold over a producer and a product",
        "fo_grid := for x in 1..4, y in [2, 3]\n\
         fo_pair(x: u64, y: u64) -> (x: u64, y: u64) := {\n    x := x\n    y := y\n}\n\
         fo_area(acc: u64, p: {x: u64, y: u64}) -> (acc: u64) := {\n    acc := acc + p.x * p.y\n}\n\
         fo_order(acc: u64, x: u64, y: u64) -> (acc: u64) := {\n    acc := acc * 10 + x * y\n}\n\
         fo_total := fold(fo_grid, fo_area, 0, map: fo_pair)\n\
         fo_digits := fold(fo_grid, fo_order, @X@)\n",
    ),
    form(
        "elements filled by name, alias and position",
        "fo_mix(a: u64, b: u64) -> (y: f64) := {\n    y := to_f64(a * 100 + b)\n}\n\
         fo_add(acc: f64, b: u64, a: u64) -> (acc: f64) := {\n    acc := acc + to_f64(a * 100 + b)\n}\n\
         fo_named := fold(for a in 0..{fo_n}, b in 10..12, f64_add(_, _), 0.0, map: fo_mix(b: _, a: _))\n\
         fo_aliased := fold(for a in 0..{fo_n}, b in 10..12, f64_add(_, _), 0.0, map: fo_mix(a: _ as b, b: _ as a))\n\
         fo_positional := fold(for a in 0..{fo_n}, b in 10..12, f64_add(_, _), 0.0, map: fo_mix(b: _ as x, a: _ as y))\n\
         fo_stepped := fold(for a in 0..{fo_n}, b in 10..12, fo_add, (@X@) as f64)\n",
    ),
    inlined(
        "`any_of` and `all_of`",
        "fo_any := any_of(for i in 0..{fo_n}, map: u64_gt(_, @X@))\n\
         fo_all := all_of(for i in 0..{fo_n}, map: u64_lt(_, @X@ + 3))\n\
         fo_none := any_of(for i in 0..{fo_n}, map: fo_gap) && all_of(for i in 0..{fo_n}, map: fo_gap)\n\
         fo_gap(i: u64) -> (b: bool) := {\n    b := value_if(i % 2 == 0, i < 100)\n}\n",
        "fo_any := @N@ > @X@ + 1\nfo_all := @N@ <= @X@ + 3\nfo_none := @N@ > 0\n",
        &["fo_any", "fo_all", "fo_none"],
    ),
    inlined(
        "a fold over zipped list wires, a record's members and a list literal",
        "fo_l := [@X@, 2, 3]\n\
         fo_zm(a: u64, b: u64) -> (y: f64) := {\n    y := to_f64(a * b)\n}\n\
         fo_z := sum_of(for (a, b) in (fo_l, [4, 5, 6]), map: fo_zm)\n\
         fo_pr := stability_profile([1.0, 1.1, 0.9, 1.0, 1.05, 0.95], [2, 4, 6], min_samples: 2, margin: 0.5)\n\
         fo_q(s: bool, c: f64, k: u64) -> (y: bool) := {\n    y := s && c * k > 1.0\n}\n\
         fo_zq := any_of(for (s, c, k) in (fo_pr.stable, fo_pr.center, [2, 4, 6]), map: fo_q)\n\
         fo_zt := count_of(for (a, b) in zip_truncate(fo_l, 0..{fo_n}), map: fo_zm)\n",
        "fo_z := to_f64(@X@ * 4 + 28)\nfo_zq := true\nfo_zt := min(3, @N@)\n",
        &["fo_z", "fo_zq", "fo_zt"],
    ),
    // A fold and the reducers as operands, each over a `for` whose text
    // ends in a `where` or an order the rest of the expression follows:
    // the printer writes each so it parses back to the same tree.
    inlined(
        "a reducer as the operand of a binary and a unary operator",
        "fo_ob := count_of(for i in 0..{fo_n} order lex/2, map: fo_sample) * 10 + @X@\n\
         fo_ou := -sum_of(for i in 0..{fo_n} where {i} < 3, map: to_f64(_))\n\
         fo_on := !all_of(for i in 0..{fo_n} order lex/4, map: u64_lt(_, 3))\n",
        "fo_ob := min(@N@, 2) * 10 + @X@\n\
         fo_ou := -to_f64(min(@N@, 3) * (min(@N@, 3) - 1) / 2)\n\
         fo_on := @N@ > 3\n",
        &["fo_ob", "fo_ou", "fo_on"],
    ),
    inlined(
        "a reducer under a cast, and a fold under a member access",
        "fo_oc := count_of(for i in 0..{fo_n} order lex/3, map: fo_sample) as f64\n\
         fo_om := fold(for i in 0..{fo_n} order lex/3, kahan_step, kahan(0.0, 0.0), map: to_f64(_)).sum\n",
        "fo_oc := (min(@N@, 3)) as f64\n\
         fo_om := to_f64(min(@N@, 3) * (min(@N@, 3) - 1) / 2)\n",
        &["fo_oc", "fo_om"],
    ),
    inlined(
        "a reducer as a call's argument and as a list's element",
        "fo_oa := max(sum_of(for i in 0..{fo_n} where {i} > 0, map: to_f64(_)), 0.5)\n\
         fo_ol := [count_of(for i in 0..{fo_n} order lex/2, map: fo_sample), @X@, 4]\n",
        "fo_oa := max(to_f64(@N@ * (@N@ - 1) / 2), 0.5)\n\
         fo_ol := [min(@N@, 2), @X@, 4]\n",
        &["fo_oa", "fo_ol"],
    ),
    // A fold's source that reads a placeholder inside an expression
    // beside a bare name, a slice whose bounds are bare names, and a
    // composed name (comprehension_forms.md §3.1.5), each against its
    // value computed by the list nodes.
    inlined(
        "a fold over a placeholder inside a source's expression, a bare slice and a composed name",
        "fo_xs := [(@X@) % 7, 2, 3, 4, 5, 6]\n\
         fo_lo := (@X@) % 2\n\
         fo_kc := \"a\"\n\
         fo_c_a := [@X@, 4]\n\
         fo_cn(n: u64, x: dyn) -> (n: u64) := {\n    n := n + 1\n}\n\
         fo_pa := sum_of(for x in vec_tail(fo_xs, {fo_n}), map: to_f64(_))\n\
         fo_pb := sum_of(for x in fo_xs[{fo_lo}..{fo_n}], map: to_f64(_))\n\
         fo_pc := sum_of(for x in fo_xs[fo_lo..fo_n], map: to_f64(_))\n\
         fo_pd := count_of(for x in vec_tail(fo_xs, {fo_n} - 1), map: to_f64(_))\n\
         fo_pe := fold(for x in {fo_c_{fo_kc}}, fo_cn, 0)\n",
        "fo_xs := [(@X@) % 7, 2, 3, 4, 5, 6]\n\
         fo_lo := (@X@) % 2\n\
         fo_pa := to_f64(vec_sum_u64(vec_tail(fo_xs, fo_n)))\n\
         fo_pb := to_f64(vec_sum_u64(fo_xs[fo_lo..fo_n]))\n\
         fo_pc := to_f64(vec_sum_u64(fo_xs[fo_lo..fo_n]))\n\
         fo_pd := vec_len_u64(vec_tail(fo_xs, fo_n - 1))\n\
         fo_pe := 2\n",
        &["fo_pa", "fo_pb", "fo_pc", "fo_pd", "fo_pe"],
    ),
    // Folds whose predicates read a record's members through the
    // placeholder of the member's path (comprehension_forms.md §3.1.5),
    // as a comparison's operand, inside a call, in arithmetic and on
    // both sides of `&&`, each against its value in closed form.
    inlined(
        "a fold whose predicate reads a record member's placeholder",
        "fo_rg(lo: u64, hi: u64) -> (lo: u64, hi: u64) := {\n    lo := lo\n    hi := hi\n}\n\
         fo_b := fo_rg((@X@) % 4, (@X@) % 4 + 3)\n\
         fo_ma := sum_of(for i in 0..{fo_n} where {i} > {fo_b.lo}, map: to_f64(_))\n\
         fo_mb := count_of(for i in 0..{fo_n} where {i} >= {fo_b.lo} && {i} < {fo_b.hi}, map: to_f64(_))\n\
         fo_mc := count_of(for i in 0..{fo_n} where to_f64({i}) > to_f64({fo_b.lo}) + 0.5, map: to_f64(_))\n\
         fo_md := count_of(for i in 0..{fo_n} where {i} * 2 >= {fo_b.hi} * 2, map: to_f64(_))\n",
        "fo_lo := (@X@) % 4\n\
         fo_hi := fo_lo + 3\n\
         fo_t := max(fo_n, fo_lo + 1)\n\
         fo_ma := to_f64(fo_t * (fo_t - 1) / 2 - fo_lo * (fo_lo + 1) / 2)\n\
         fo_mb := max(min(fo_hi, fo_n), fo_lo) - fo_lo\n\
         fo_mc := fo_t - (fo_lo + 1)\n\
         fo_md := max(fo_n, fo_hi) - fo_hi\n",
        &["fo_ma", "fo_mb", "fo_mc", "fo_md"],
    ),
    form(
        "a module parameter of the comprehension type `for`",
        "fo_total(src: for, f: fn(...) -> f64) -> (t: f64) := {\n    t := sum_of(src, map: f) + mean_of(src, map: f)\n}\n\
         fo_t := fo_total(for i in 0..{fo_n}, fo_sample)\n\
         fo_u := fo_total(for i in 1..3, j in 0..@N@, f64_add(_, _))\n",
    ),
];

/// The constants fixed at initialization (polydat_grammar.md §8.1,
/// late_constants).
/// The streams the [`STREAMS`] forms read, which [`run_on`] appends to
/// before each cycle's reads ([`append_streams`]).
const STREAM_HEAD: &str = "extern st_xs: stream(f64, keep: 16)\n\
    extern st_ts: stream(u64, keep: 16)\n\
    type StSample := {a: f64, b: u64}\n\
    extern st_rec: stream(StSample, keep: 16)\n\
    shared st_sh: stream(f64, keep: 8) := []\n\
    shared st_dx: stream(f64, distributed: true) := []\n\
    st_all := st_xs\n";

/// The stream forms (carried_folds.md §3), each after [`STREAM_HEAD`].
const STREAMS: &[Form] = &[
    inlined(
        "a growing carry by a library step",
        "st_s := fold(for x in st_xs, f64_add(_, _), 0.0)\n",
        "st_s := fold(for x in st_all, f64_add(_, _), 0.0)\n",
        &["st_s"],
    ),
    inlined(
        "a reducer over a stream, its map in the short form",
        "st_m := mean_of(for x in st_xs, map: x * 2.0)\n",
        "st_m := mean_of(for x in st_all, map: f64_mul(_, 2.0))\n",
        &["st_m"],
    ),
    inlined(
        "a sliding window refolded",
        "st_w := fold(for x in st_xs, welford_step, welford_init(), last: 4)\nst_wm := st_w.mean\n",
        "st_tail := vec_tail(st_xs, 4)\n\
         st_w := fold(for x in st_tail, welford_step, welford_init())\nst_wm := st_w.mean\n",
        &["st_wm"],
    ),
    form(
        "a sliding window carried by its inverse",
        "st_k := fold(for x in st_xs, kahan_step, kahan(0.0, 0.0), last: 3, unstep: kahan_unstep)\n\
         st_ks := st_k.sum + (@X@) as f64\n",
    ),
    form(
        "segments by count, their count and open segment",
        "st_seg := fold(for x in st_xs, f64_add(_, _), 0.0, split: n == 3, keep: 4)\n\
         st_closed := stream_count(st_seg)\nst_open := stream_open(st_seg)\n",
    ),
    form(
        "segments by the data",
        "st_dips := fold(for x in st_xs, f64_add(_, _), 0.0, split: x < 1.0, keep: 4)\n",
    ),
    form(
        "segments by the accumulator",
        "st_runs := fold(for x in st_xs, f64_add(_, _), 0.0, split: acc >= 4.0, keep: 4)\n",
    ),
    form(
        "segments of a zip, by one stream, accumulating the other",
        "st_z := fold(for (x, t) in (st_xs, st_ts), f64_add(_, _), 0.0, map: x, \
         split: t / 4 != prev.t / 4, keep: 4)\n",
    ),
    form(
        "a cascade over a product stream",
        "st_c1 := fold(for x in st_xs, f64_add(_, _), 0.0, split: n == 2, keep: 8)\n\
         st_c2 := fold(for p in st_c1, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n\
         st_c2n := stream_count(st_c2)\n",
    ),
    form(
        "a child's feeding fold, alone: segments of its own stream, `keep:` left at 1",
        "st_fd := fold(for x in st_xs, f64_add(_, _), 0.0, split: n == 3)\n\
         st_fdn := stream_count(st_fd) + (@X@)\nst_fdo := stream_open(st_fd)\nst_fdk := st_fd\n",
    ),
    form(
        "a stream of records, split on one member, accumulating another",
        "st_rs := fold(for r in st_rec, welford_step, welford_init(), map: r.a, \
         split: r.b != prev.b, keep: 4)\nst_rsm := st_rs.mean\n",
    ),
    form(
        "a shared stream the scope owns, folded, counted and ended",
        "st_hs := fold(for x in st_sh, f64_add(_, _), 0.0)\n\
         st_hn := stream_count(st_sh) + (@X@)\nst_he := stream_ended(st_sh)\n\
         st_hd := stream_dropped(st_sh)\nst_hk := st_sh\n",
    ),
    form(
        "segments and a cascade over a shared stream",
        "st_hb := fold(for x in st_sh, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n\
         st_hq := fold(for b in st_hb, welford_step, welford_init(), split: n == 2, keep: 4)\n\
         st_hqm := st_hq.mean\nst_ho := stream_open(st_hb)\n",
    ),
    form(
        "a Welford of a shared stream, its map in the short form",
        "st_hw := fold(for x in st_sh, welford_step, welford_init(), map: x * 2.0)\n\
         st_hwn := st_hw.n + (@X@)\n",
    ),
    form(
        "a distributed stream's sum and Welford, combined across kernels",
        "st_ds := fold(for x in st_dx, f64_add(_, _), 0.0)\n\
         st_dw := fold(for x in st_dx, welford_merge, welford_init(), map: welford_of(x))\n\
         st_dwm := st_dw.mean + (@X@) as f64\nst_dn := stream_count(st_dx)\n",
    ),
    form(
        "a distributed stream's Kahan sum and extrema, by the library's merges",
        "st_dk := fold(for x in st_dx, kahan_merge, kahan(0.0, 0.0), map: kahan_of(_))\n\
         st_dlo := fold(for x in st_dx, min_merge, extremum(0, 0.0), map: extremum_of(_))\n\
         st_dhi := fold(for x in st_dx, max_merge, extremum(0, 0.0), map: extremum_of(_))\n\
         st_dr := st_dhi.m - st_dlo.m + st_dk.sum\n",
    ),
    inlined(
        "the short form of a map on a fold over a range",
        "st_q := fold(for i in 0..@N@, u64_add(_, _), @X@, map: i * 3)\n",
        "st_q := fold(for i in 0..@N@, u64_add(_, _), @X@, map: u64_mul(_, 3))\n",
        &["st_q"],
    ),
    inlined(
        "a split by name over a stream of records, its parameters the record",
        "st_chg(cur: StSample, prev: StSample) -> (b: bool) := {\n    b := cur.b != prev.b\n}\n\
         st_ns := fold(for r in st_rec, welford_step, welford_init(), map: r.a, split: st_chg, \
         keep: 4)\nst_nsm := st_ns.mean\n",
        "st_ns := fold(for r in st_rec, welford_step, welford_init(), map: r.a, \
         split: r.b != prev.b, keep: 4)\nst_nsm := st_ns.mean\n",
        &["st_nsm"],
    ),
    inlined(
        "a split and a map by name over a tuple clause, `cur` and `prev` its record",
        "type StPair := {x: f64, t: u64}\n\
         st_cross(cur: StPair, prev: StPair, span: u64) -> (b: bool) := {\n    \
         b := cur.t / span != prev.t / span\n}\n\
         st_xof(cur: StPair) -> (y: f64) := {\n    y := cur.x\n}\n\
         st_nz := fold(for (x, t) in (st_xs, st_ts), f64_add(_, _), 0.0, map: st_xof, \
         split: st_cross(cur: _, prev: _, span: 4), keep: 4)\n",
        "st_nz := fold(for (x, t) in (st_xs, st_ts), f64_add(_, _), 0.0, map: x, \
         split: t / 4 != prev.t / 4, keep: 4)\n",
        &["st_nz"],
    ),
    inlined(
        "a module whose output is a stream, its fold's products",
        "st_seg_of(source: for, map: fn(...) -> f64, split: fn(...) -> bool) \
         -> (w: stream(Welford)) := {\n    \
         w := fold(source, welford_step, welford_init(), map: map, split: split, keep: 4)\n}\n\
         st_mo := st_seg_of(for x in st_xs, map: x, split: n == 3)\n\
         st_mom := st_mo.mean\nst_mon := stream_count(st_mo)\n",
        "st_mo := fold(for x in st_xs, welford_step, welford_init(), map: x, split: n == 3, \
         keep: 4)\nst_mom := st_mo.mean\nst_mon := stream_count(st_mo)\n",
        &["st_mom", "st_mon"],
    ),
    inlined(
        "a stdlib segmenting reducer",
        "st_ks := kahan_segments(for x in st_xs, map: x, split: x < 1.0, keep: 4)\n\
         st_kss := st_ks.sum\n",
        "st_ks := fold(for x in st_xs, kahan_step, kahan(0.0, 0.0), map: x, split: x < 1.0, \
         keep: 4)\nst_kss := st_ks.sum\n",
        &["st_kss"],
    ),
];

const LATES: &[Form] = &[
    inlined(
        "an extern captured by a const into a constant parameter",
        "extern l_len: u64 = 1000\nconst l_n := l_len\nl_y := shuffle(@X@, size: l_n)\n",
        "l_y := shuffle(@X@, size: 1000)\n",
        &["l_y"],
    ),
    inlined(
        "a const expression over an extern into a constant parameter",
        "extern l_len: u64 = 500\nconst l_n := l_len * 2 + @N@\nl_y := shuffle(@X@, size: l_n)\nl_shown := l_n + @X@\n",
        "l_y := shuffle(@X@, size: 100@N@)\nl_shown := 100@N@ + @X@\n",
        &["l_y", "l_shown"],
    ),
    inlined(
        "a late constant in a partial application",
        "extern l_len: u64 = 64\nconst l_n := l_len\n\
         l_ap(f: fn(u64) -> u64, x: u64) -> (y: u64) := { y := f(x) }\n\
         l_y := l_ap(shuffle(_, size: l_n), @X@)\n",
        "l_y := shuffle(@X@, size: 64)\n",
        &["l_y"],
    ),
    inlined(
        "a late constant in a fold's map and bound",
        "extern l_len: u64 = 16\nconst l_n := l_len\n\
         l_s := fold(for i in 0..{l_n}, u64_add(_, _), @X@, map: shuffle(_, size: l_n))\n",
        "l_s := @X@ + 120\n",
        &["l_s"],
    ),
    form(
        "a `for` element into a constant parameter",
        "for l_len in 16, 64, 16 {\n    l_y := shuffle(cycle, size: l_len)\n}\nl_o := @X@\n",
    ),
    inlined(
        "a late `vec_u64` constant read as a value",
        "extern l_v: vec_u64 = [2, 3, @N@]\nconst l_c := l_v\nl_s := vec_sum(l_c) + @X@\n",
        "l_s := 5 + @N@ + @X@\n",
        &["l_s"],
    ),
    inlined(
        "a late `vec_u64` constant into a list parameter",
        "extern l_r: vec_u64 = [3, 1@N@]\nconst l_rl := l_r\n\
         (l_d0, l_d1) := mixed_radix(@X@, l_rl)\nl_m := l_d0 * 100 + l_d1\n",
        "(l_d0, l_d1) := mixed_radix(@X@, 3, 1@N@)\nl_m := l_d0 * 100 + l_d1\n",
        &["l_m"],
    ),
];

/// The `vec_u64` and `vec_bool` list forms (type_system.md §1.7).
const LISTS: &[Form] = &[
    inlined(
        "a `vec_u64` literal and its families",
        "ls_u := [3, 1, @N@]\nls_a := vec_len(ls_u) + vec_max(ls_u) + vec_min(ls_u)\nls_c := vec_contains(ls_u, @X@)\n",
        "ls_a := 3 + max(3, @N@) + min(1, @N@)\nls_c := @X@ == 3 || @X@ == 1 || @X@ == @N@\n",
        &["ls_a", "ls_c"],
    ),
    form(
        "a `vec_bool` literal and its families",
        "ls_b := [true, false, true]\nls_t := vec_count_true(ls_b) + @X@\nls_h := vec_contains(ls_b, false)\nls_at := vec_at(ls_b, @X@)\n",
    )
    .may_be_none(),
    form(
        "a `vec_u64` extern and its reductions",
        "extern ls_e: vec_u64 = [5, 7]\nls_s := vec_sum(ls_e) + @X@\nls_m := vec_mean(ls_e)\nls_v := vec_variance(ls_e)\n",
    ),
    form(
        "a `vec_bool` extern widened to `vec_u64`",
        "extern ls_f: vec_bool = [true, false, true]\nls_lo := vec_min(ls_f)\nls_s := vec_sum(ls_f) + @X@\nls_below := vec_count_below(ls_f, 1)\n",
    ),
    form(
        "lists parsed from text, typed and positioned",
        "ls_t := str_to_vec_u64(\"[1, 2, @N@]\")\nls_q := str_to_vec_bool(\"[true, false]\")\n\
         ls_ty := type_of([true, false])\nls_p := vec_position(ls_t, @X@)\n",
    ),
    inlined(
        "list literals of values computed per cycle",
        "ls_w := [@X@, @X@ + 1, @N@]\nls_wa := vec_len(ls_w) + vec_at(ls_w, 1)\n\
         ls_wf := [(@X@) as f64, 2, 0.5]\nls_wb := [@X@ > 2, true]\nls_ws := [\"n{@X@}\", \"b\"]\n\
         ls_wi := [to_i64(@X@), -1]\nls_wl := vec_len(ls_wf) + vec_len(ls_wb) + vec_len(ls_ws) + vec_len(ls_wi)\n",
        "ls_wa := 3 + @X@ + 1\nls_wl := 9\n",
        &["ls_wa", "ls_wl"],
    ),
    inlined(
        "a postfix index over a list, a member and a literal",
        "ls_u := [3, 1, @N@, @X@]\nls_i := ls_u[@X@ % 4] + [@X@, 9][1]\n\
         ls_m := stability_profile([1.0, 1.1, 0.9, 1.0], [2, 4], margin: 0.5).covered[1] + @X@\n",
        "ls_u := [3, 1, @N@, @X@]\nls_i := vec_at(ls_u, @X@ % 4) + 9\nls_m := 4 + @X@\n",
        &["ls_i", "ls_m"],
    ),
    inlined(
        "every slice form",
        "ls_u := [3, 1, @N@, @X@, 7]\nls_s := ls_u[1..3]\nls_si := ls_u[1..=3]\nls_so := ls_u[(@X@ % 5)..]\n\
         ls_sh := ls_u[..2]\nls_sx := ls_u[..=@N@]\nls_sl := vec_len(ls_u[@X@..@X@ + 2]) + vec_len(ls_u[..])\n",
        "ls_u := [3, 1, @N@, @X@, 7]\nls_s := vec_slice(ls_u, 1, 3)\nls_si := vec_slice(ls_u, 1, 4)\n\
         ls_so := vec_slice(ls_u, @X@ % 5, 9)\nls_sh := vec_slice(ls_u, 0, 2)\nls_sx := vec_slice(ls_u, 0, @N@ + 1)\n\
         ls_sl := vec_len(vec_slice(ls_u, @X@, @X@ + 2)) + 5\n",
        &["ls_s", "ls_si", "ls_so", "ls_sh", "ls_sx", "ls_sl"],
    ),
    form(
        "a tail, a last element and an index past the end",
        "ls_e := [2, 4, 6, @X@]\nls_t := vec_tail(ls_e, @X@ % 6)\nls_l := vec_last(ls_t)\n\
         ls_tl := vec_len(ls_t)\nls_past := ls_e[@X@ + 10]\n",
    )
    .may_be_none(),
    form(
        "list equality and intersection",
        "ls_a := [1, 2, @N@]\nls_b := [@N@, 2, 1]\nls_same := vec_set_eq(ls_a, ls_b)\nls_eq := vec_eq(ls_a, ls_b)\n\
         ls_both := vec_intersect_count(ls_a, [@N@]) + @X@\n",
    ),
];

/// The window every predicate form reads.
const PRED_HEAD: &str = "extern p_xs: vec_f64 = \"[1.0, 1.1, 0.9, 1.0]\"\n";

/// The predicate rule and the stability nodes (library_catalog.md,
/// "Predicate names", "Stability over several scales"), each after
/// [`PRED_HEAD`].
const PREDICATES: &[Form] = &[
    form("a predicate bare", "p_ok := is_stable(p_xs, 0.1, 2)\n"),
    form(
        "a predicate negated and combined",
        "p_ok := !is_stable(p_xs, 0.1, 2) || @X@ > 2\n",
    ),
    form(
        "a predicate as a condition",
        "p_ok := if(is_stable(p_xs, 0.1, 2), @X@, 0)\n",
    ),
    form(
        "`has_value` over a value that may be `None`",
        "p_ok := has_value(vec_at([1, 2], @X@))\n",
    )
    .read_by_presence(),
    form(
        "`default_or` over a division by zero and an index past the end",
        "p_dv := default_or(10 / ((@X@) % 3), 99)\np_dx := default_or(vec_at([1, 2], @X@), 7)\n",
    )
    .read_by_presence(),
    form(
        "`has_value` over a profile's settled scale in a module",
        "p_m(w: vec_f64) -> (ok: bool, at: u64) := {\n    pr := stability_profile(w, [4])\n    \
         ok := has_value(pr.settled_scale)\n    at := default_or(pr.settled_scale, 0)\n}\n\
         p_s := p_m([1.0, 1.0, 1.0, (@X@) as f64])\n",
    )
    .read_by_presence(),
    form(
        "the `stable` member of `stability`",
        "p_ok := stability(p_xs, 0.1, 2).stable && true\np_s := stability(p_xs, 0.1, @N@ + 1)\np_l := p_s.level\n",
    ),
    form(
        "`stability_profile`",
        "p_pr := stability_profile(p_xs, [2, 4], margin: 0.2)\np_st := p_pr.settled_scale\np_n := vec_sum(p_pr.n) + @X@\n",
    ),
    form(
        "`stability_profile` with a reducer function",
        "p_pr := stability_profile(p_xs, [2, 4], buckets: 2, reducer: vec_max_f64, min_samples: 2)\n\
         p_lo := vec_sum(p_pr.min) + (@X@) as f64\n",
    )
    .may_be_none(),
    form(
        "`true` and `false` literals",
        "p_t := true\np_f := !false && p_t\np_x := if(p_t, @X@, 0)\n",
    ),
];

/// The operand every form reads: the coordinate, computed wires, and a
/// wire over an extern.
const OPERANDS: &[(&str, &str)] = &[
    ("cycle", ""),
    ("cycle + 1", ""),
    ("mod(cycle, 5)", ""),
    ("hash_range(cycle, 7)", ""),
    ("op_w", "extern op_e: u64 = 3\nop_w := cycle + op_e\n"),
];

/// Statements the compiler refuses, each appended to a program that
/// builds without it, with a part of the sentence it must be refused
/// with.
const REFUSALS: &[(&str, &str)] = &[
    (
        "shared rf_s: stream(f64) := [1.0]\n",
        "a `shared` stream starts as `[]`",
    ),
    (
        "extern rf_s: stream(f64, distributed: true)\n",
        "`distributed: true` is a `shared` stream's",
    ),
    (
        "shared rf_s: stream(f64, distributed: true) := []\nrf_w := fold(for x in rf_s, welford_step, welford_init())\n",
        "whose folds combine accumulators",
    ),
    (
        "shared rf_s: stream(f64, distributed: true) := []\nrf_w := fold(for x in rf_s, f64_add(_, _), 0.0, last: 2)\n",
        "so `last:`, a window of the last elements, has no elements to act on",
    ),
    (
        "shared rf_s: stream(f64) := []\nextern rf_t: stream(f64)\nrf_z := fold(for (x, y) in (rf_s, rf_t), f64_add(_, _), 0.0, map: x)\n",
        "which is no `shared` stream",
    ),
    (
        "rf_a := f64_add(1.0, _) * 2.0\n",
        "`f64_add(1.0, _)` has a hole `_`, so it is a function, and only a function-typed module parameter takes one",
    ),
    (
        "rf_a := f64_add(a: 1.0, b: _)\n",
        "`f64_add(a: 1.0, b: _)` has a hole `_`, so it is a function",
    ),
    ("rf_a := hash(_ + 1)\n", "the hole `_` at line"),
    (
        "rf_ap(f: fn(f64, f64) -> f64, x: f64) -> (y: f64) := { y := f(x, x) }\nrf_a := rf_ap(f64_add(a: _ as z, b: _ as z), 1.0)\n",
        "two holes are named `z`",
    ),
    (
        "rf_ap(f: fn(f64) -> f64, x: f64) -> (y: f64) := { y := f(x) }\nrf_a := rf_ap(f64_add(a: 1.0, b: _ as f64), 1.0)\n",
        "is named `f64`, which is a type; `as` after `_` names the open parameter and never casts",
    ),
    (
        "rf_p := date_components(cycle)\nrf_a := rf_p.nope\n",
        "`rf_p` has members `year`, `month`, `day`, `hour`, `minute`, `second`, `millis`, and no member `nope`",
    ),
    (
        "rf_a := date_components(cycle).nope\n",
        "has members `year`, `month`, `day`, `hour`, `minute`, `second`, `millis`, and no member `nope`",
    ),
    (
        "rf_a := cycle.m\n",
        "`cycle` is a u64, not a record, so it has no member `m`",
    ),
    (
        "rf_a := date_components(cycle) + 1\n",
        "`date_components(cycle)` is a record with members `year`, `month`, `day`, `hour`, `minute`, `second`, `millis`, and an operand of `+` is one value",
    ),
    (
        "rf_p := date_components(cycle)\nrf_a := if(rf_p, 1, 2)\n",
        "the condition of `if` is a truth, and a record has none",
    ),
    (
        "rf_p := date_components(cycle)\nrf_a := hash(rf_p)\n",
        "and the parameter `input` of `hash` takes one value",
    ),
    (
        "(rf_1, rf_2, rf_3, rf_4, rf_5, rf_6, rf_7, rf_8) := date_components(cycle)\n",
        "`date_components` has 7 outputs",
    ),
    (
        "extern rf_v: vec_u64 = [2, 3]\nrf_a := mixed_radix(cycle, rf_v)\n",
        "mixed_radix: radixes takes a value fixed for the kernel's life; `rf_v` reads the extern `rf_v`, which a host may set at any time",
    ),
    (
        "rf_a := shuffle(cycle, size: cycle)\n",
        "shuffle: size takes a value fixed for the kernel's life; `cycle` reads the input `cycle`, which changes every cycle",
    ),
    (
        "extern rf_e: u64 = 8\nrf_a := shuffle(cycle, size: rf_e)\n",
        "`rf_e` reads the extern `rf_e`, which a host may set at any time",
    ),
    (
        "_ := cycle\n",
        "is reserved: it is the hole of a partial application",
    ),
    (
        "rf_a := fold(3, u64_add(_, _), 0)\n",
        "`fold`: its source `3` is no comprehension",
    ),
    (
        "rf_a := mean_of(3, map: to_f64(_))\n",
        "its parameter `source` is the comprehension type `for`, and `3` is no comprehension",
    ),
    (
        "rf_m(x: f64) -> (y: fn(f64) -> f64) := { y := x }\n",
        "a module answers values, and a function is never returned",
    ),
    (
        "type RfT := {a: u64}\ntype RfT := {b: u64}\n",
        "a type is declared once in a scope",
    ),
    (
        "rf_m(a: u64) -> (o: RfNope) := {\n    o := a\n}\n",
        "`RfNope` is not a type",
    ),
    (
        "shared rf_w: {n: u64} := date_components(cycle)\n",
        "a cell of a record {n: u64} starts from a value of its type",
    ),
    (
        "rf_a := [1, true]\n",
        "a list literal holds numbers, strings or bools, one kind",
    ),
    (
        "rf_a := [cycle, true]\n",
        "a list literal holds numbers, strings or bools, one kind",
    ),
    (
        "rf_a := [cycle, -1]\n",
        "no integer type holds every value of both",
    ),
    (
        "rf_a := [[1, 2], cycle]\n",
        "an element of a list is a number, a string or a bool",
    ),
    (
        "rf_a := assert_one_of(cycle, [cycle, 1])\n",
        "its element `cycle` is not a literal",
    ),
    (
        "extern rf_v: vec_u64 = [cycle]\n",
        "its element `cycle` is not a literal",
    ),
    (
        "rf_a := [1, 2][1..=]\n",
        "a slice's `..=` names its last position",
    ),
    (
        "rf_a := any_of(for i in 0..3, map: to_f64(_))\n",
        "fn(...) -> bool",
    ),
    (
        "rf_k(f: fn(f64) -> f64, x: f64) -> (y: f64) := {\n    g := f\n    y := x\n}\nrf_a := rf_k(f64_neg, 1.0)\n",
        "is never stored in a wire, an output, a list or a cell",
    ),
    (
        "rf_ap(f: fn(f64) -> f64, x: f64) -> (y: f64) := { y := f(x) }\nrf_a := rf_ap(f64_add, 1.0)\n",
        "a function argument takes the parameter's arguments in order",
    ),
    (
        "extern rf_d: vec_u64 = [1, -2]\n",
        "value -2 out of u64 range",
    ),
    (
        "rf_a := stability_profile([1.0, 2.0], [2], \"bogus\")\n",
        "unknown unit",
    ),
    (
        "rf_ap2(f: fn(u64, u64) -> u64, x: u64) -> (y: u64) := { y := f(x, x) }\nrf_a := rf_ap2(hash_range(_, _), cycle)\n",
        "hash_range: max takes a value fixed for the kernel's life; `cycle` reads the input `cycle`, which changes every cycle",
    ),
    (
        "rf_a := fold(for i in 1..4, u64_add(_, _), 0, map: hash_range(7, _))\n",
        "its map `hash_range(7, _)` leaves it open, and the fold fills it with the element `i`, which changes every tuple",
    ),
    (
        "rf_ap(f: fn(u64, vec_u64) -> u64, x: u64) -> (y: u64) := { y := f(x, [2, 3]) }\nrf_a := rf_ap(mixed_radix(_, _), cycle)\n",
        "the hole leaves the list constant `radixes` of `mixed_radix` open",
    ),
    (
        "rf_any(f: fn(...) -> u64, x: u64) -> (y: u64) := { y := f(\"{}\", x) }\nrf_a := rf_any(printf, cycle)\n",
        "bound to `printf`, and `printf(\"{}\", cycle)` answers a str, which does not reach u64",
    ),
    (
        "rf_none(g: fn() -> f64) -> (y: f64) := { y := g() }\nrf_a := rf_none(f64_neg)\n",
        "its parameter `g` is fn() -> f64, and `f64_neg` is fn(f64) -> f64",
    ),
    // A predicate expression the build cannot build over its operands'
    // types is refused when the comprehension is built
    // (comprehension_forms.md §10.7.0): an unknown function, a type
    // error and a division by a written `0`; and a predicate that is no
    // expression. Each in a `for` statement, a producer a `fold` reads
    // and a `fold`'s source.
    (
        "for rf_i in 0..3 where nosuch({rf_i}) > 1 {\n    rf_q := hash(rf_i)\n}\n",
        "predicate `nosuch({rf_i}) > 1`: unknown function: 'nosuch' in 'nosuch({rf_i})'",
    ),
    (
        "rf_p := for rf_i in 0..3 where nosuch({rf_i}) > 1\nrf_a := fold(rf_p, u64_add(_, _), 0)\n",
        "predicate `nosuch({rf_i}) > 1`: unknown function: 'nosuch' in 'nosuch({rf_i})'",
    ),
    (
        "rf_a := fold(for rf_i in 0..3 where nosuch({rf_i}) > 1, u64_add(_, _), 0)\n",
        "predicate `nosuch({rf_i}) > 1`: unknown function: 'nosuch' in 'nosuch({rf_i})'",
    ),
    (
        "for rf_i in 0..3 where {rf_i} + -1 > 0 {\n    rf_q := hash(rf_i)\n}\n",
        "`({rf_i} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "rf_p := for rf_i in 0..3 where {rf_i} + -1 > 0\nrf_a := fold(rf_p, u64_add(_, _), 0)\n",
        "`({rf_i} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "rf_a := fold(for rf_i in 0..3 where {rf_i} + -1 > 0, u64_add(_, _), 0)\n",
        "`({rf_i} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "for rf_i in 0..3 where {rf_i} / 0 > 1 {\n    rf_q := hash(rf_i)\n}\n",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        "rf_p := for rf_i in 0..3 where {rf_i} / 0 > 1\nrf_a := fold(rf_p, u64_add(_, _), 0)\n",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        "rf_a := fold(for rf_i in 0..3 where {rf_i} / 0 > 1, u64_add(_, _), 0)\n",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        "for rf_i in 0..3 where {rf_i} ++ 1 {\n    rf_q := hash(rf_i)\n}\n",
        "the predicate `{rf_i} ++ 1` is no expression: expected expression, got `+`",
    ),
    (
        "rf_p := for rf_i in 0..3 where {rf_i} ++ 1\n",
        "the predicate `{rf_i} ++ 1` is no expression: expected expression, got `+`",
    ),
    (
        "rf_a := fold(for rf_i in 0..3 where {rf_i} ++ 1, u64_add(_, _), 0)\n",
        "the predicate `{rf_i} ++ 1` is no expression: expected expression, got `+`",
    ),
    // A record member's placeholder in a predicate that the record
    // lacks, or whose base is no record.
    (
        "rf_d := date_components(cycle)\nrf_a := fold(for rf_i in 0..3 where {rf_i} > {rf_d.nope}, u64_add(_, _), 0)\n",
        "predicate placeholder `{rf_d.nope}`: `rf_d` has members `year`, `month`, `day`, `hour`, \
         `minute`, `second`, `millis`, and no member `nope`",
    ),
    (
        "rf_p := for rf_i in 0..3 where {rf_i} > {cycle.n}\nrf_a := fold(rf_p, u64_add(_, _), 0)\n",
        "predicate placeholder `{cycle.n}`: `cycle` is neither a record nor a cursor in this \
         scope, so it has no `n`",
    ),
];

/// A traversal body over the forms' scope, or none: records bound,
/// read by member and destructured in a body, a function passed and a
/// reducer and a predicate called from one, over the body's element.
const SCOPES: &[&str] = &[
    "",
    "for sc_k in 1..3 {\n    sc_d := date_components(sc_k * 86400000)\n    sc_h := sc_d.day + sc_k\n    \
     (sc_y, sc_m) := date_components(sc_k)\n    sc_l := vec_len([true, false]) + sc_k\n}\n",
    "for sc_k in 1..4 {\n    sc_f := f_twice(f_scale(k: 2.0, x: _), f_v + to_f64(sc_k))\n    \
     sc_s := sum_of(for i in 0..{sc_k}, map: fo_sample)\n    sc_p := is_stable(p_xs, 0.1, 2) && sc_k > 1\n}\n",
];

/// The dimensions of a combination, in the order [`Plan::of`] reads
/// them.
fn dimensions() -> Vec<(&'static str, usize)> {
    vec![
        ("record", RECORDS.len()),
        ("function", FUNCTIONS.len()),
        ("fold", FOLDS.len()),
        ("late", LATES.len()),
        ("list", LISTS.len()),
        ("predicate", PREDICATES.len()),
        ("operand", OPERANDS.len()),
        ("trivia", 2),
        ("scope", SCOPES.len()),
        ("refusal", REFUSALS.len() + 1),
        ("stream", STREAMS.len()),
    ]
}

/// One combination: a form of each group, the operand, the layout,
/// and the refusal (0 none).
#[derive(Clone, Copy, Debug)]
struct Plan {
    record: usize,
    function: usize,
    fold: usize,
    late: usize,
    list: usize,
    predicate: usize,
    operand: usize,
    trivia: usize,
    /// Index into [`SCOPES`].
    scope: usize,
    refusal: usize,
    stream: usize,
}

impl Plan {
    fn of(v: &[usize]) -> Self {
        Plan {
            record: v[0],
            function: v[1],
            fold: v[2],
            late: v[3],
            list: v[4],
            predicate: v[5],
            operand: v[6],
            trivia: v[7],
            scope: v[8],
            refusal: v[9],
            stream: v[10],
        }
    }

    /// The groups' texts, each with its head, in program order.
    fn sections(&self) -> [String; 7] {
        [
            RECORDS[self.record].text.to_string(),
            format!("{FN_HEAD}{}", FUNCTIONS[self.function].text),
            format!("{FOLD_HEAD}{}", FOLDS[self.fold].text),
            LATES[self.late].text.to_string(),
            LISTS[self.list].text.to_string(),
            format!("{PRED_HEAD}{}", PREDICATES[self.predicate].text),
            format!("{STREAM_HEAD}{}", STREAMS[self.stream].text),
        ]
    }

    /// The form of each group, in the order of [`Plan::sections`].
    fn forms(&self) -> [&'static Form; 7] {
        [
            &RECORDS[self.record],
            &FUNCTIONS[self.function],
            &FOLDS[self.fold],
            &LATES[self.late],
            &LISTS[self.list],
            &PREDICATES[self.predicate],
            &STREAMS[self.stream],
        ]
    }
}

/// The program of `sections` under `plan`'s operand and layout, the
/// seed's number substituted, and `tail` appended.
fn assemble(plan: &Plan, sections: &[String], n: u64, tail: &str) -> String {
    let (operand, decls) = OPERANDS[plan.operand];
    let mut out = String::from("input cycle: u64\n");
    out.push_str(decls);
    for (i, s) in sections.iter().enumerate() {
        if plan.trivia == 1 {
            out.push_str(&format!("\n// section {i}: the forms below\n"));
        }
        out.push_str(s);
    }
    out.push_str(SCOPES[plan.scope]);
    if plan.trivia == 1 && !tail.is_empty() {
        out.push_str("// the refused statement\n");
    }
    out.push_str(tail);
    out.replace("@X@", &format!("({operand})"))
        .replace("@N@", &n.to_string())
}

fn parse(src: &str) -> Result<PolydatFile, String> {
    let tokens = polydat::dsl::lexer::lex(src)?;
    polydat::dsl::parser::parse(tokens)
}

/// A tree's debug form with every source position dropped, so that two
/// parses of differently laid out text compare by what they hold.
fn shape(file: &PolydatFile) -> String {
    let text = format!("{file:?}");
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(at) = rest.find("Span { ") {
        out.push_str(&rest[..at]);
        let after = &rest[at..];
        let end = after.find('}').map_or(after.len(), |e| e + 1);
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

fn panic_text(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "<non-string panic>".into())
}

fn cryptic(msg: &str) -> bool {
    let m = msg.to_lowercase();
    msg.trim().is_empty()
        || m.contains("panic")
        || m.contains("index out of bounds")
        || m.contains("unreachable")
}

/// A Rust form showing through a sentence: a debug-printed value,
/// type or tree, or a generic.
fn rust_form(msg: &str) -> Option<&'static str> {
    const FORMS: &[&str] = &[
        "Some(",
        "Ok(",
        "Err(",
        "Value::",
        "PortType::",
        "Expr::",
        "Statement::",
        "U64(",
        "F64(",
        "I64(",
        "Bool(",
        "Str(\"",
        "VecU64",
        "VecF64",
        "VecBool",
        "Vec<",
        "Box<",
        "Arc<",
        "&'static",
        "SliceArc",
        "Ident(",
        "Call {",
        "Span {",
    ];
    FORMS.iter().copied().find(|f| msg.contains(f))
}

/// Every engine and provenance mode the build has: the interpreter
/// with each cone mode, the closure tier in all four modes, native in
/// all but push alone, and pure native raw and push-pull.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for provenance in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(provenance));
    }
    if cfg!(feature = "jit") {
        for provenance in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(provenance));
        }
        for provenance in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(provenance));
        }
    }
    all
}

/// The oracle: the interpreter running every node's own body.
const ORACLE: Engine = Engine::Interpreter(JitMode::Off);

/// The cycles every program is read over.
const CYCLES: u64 = 5;

/// What one engine made of a program: its output names, and every
/// output over [`CYCLES`] cycles with its traversals' outputs.
#[derive(PartialEq, Debug)]
struct Run {
    names: Vec<String>,
    trace: Vec<String>,
}

/// A panic a build or a read of a program raised.
#[derive(Debug)]
struct Panicked {
    /// The panic's text.
    text: String,
    /// Whether it is a node's failure, raised by a read of a program
    /// that built: polydat's attributed failure of the node, with the
    /// node as written and the values it was called with
    /// ([`ATTRIBUTED`]), which is how a read reports a node that fails
    /// (`Kernel::pull`). Any other panic, of the build or of a read, is
    /// no such failure.
    node_failure: bool,
}

impl std::fmt::Display for Panicked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// The line polydat's attribution of a node's failure ends with, on
/// every engine: the values the node was called with.
const ATTRIBUTED: &str = "\n  ↳ inputs: [";

/// Build `source` on `engine` and read it. The outer error is a panic,
/// the inner one the build's sentence, or a traversal's that fails when
/// it opens.
fn run_on(source: &str, engine: Engine) -> Result<Result<Run, String>, Panicked> {
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        polydat::dsl::compile(
            source,
            &polydat::dsl::CompileOptions::default().engine(engine),
        )
    }))
    .map_err(|p| Panicked {
        text: panic_text(&p),
        node_failure: false,
    })?;
    let mut k = match built {
        Ok(k) => k,
        Err(e @ KernelError::Refused { .. }) => return Ok(Err(format!("declined: {e}"))),
        Err(e) => return Ok(Err(e.to_string())),
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut names = k.output_names();
        names.sort();
        let mut trace = Vec::new();
        for cycle in 0..CYCLES {
            append_streams(k.as_mut(), cycle)?;
            k.put_coordinates(&[cycle]);
            for name in &names {
                trace.push(format!("{cycle} {name}={:?}", k.pull(name)));
            }
        }
        k.put_coordinates(&[1]);
        traversals(k.as_mut(), &mut trace)?;
        Ok(Run { names, trace })
    }))
    .map_err(|p| {
        let text = panic_text(&p);
        Panicked {
            node_failure: text.contains(ATTRIBUTED),
            text,
        }
    })
}

/// Append to the [`STREAM_HEAD`] streams `k` declares the elements of
/// `cycle`: two each, the same on every engine.
fn append_streams(k: &mut dyn Kernel, cycle: u64) -> Result<(), String> {
    use polydat::ast::SliceArc;
    let has = |k: &dyn Kernel, n: &str| k.streams().iter().any(|s| s.name == n);
    let xs = vec![cycle as f64 * 1.5 + 0.25, ((cycle * 7) % 5) as f64];
    if has(k, "st_xs") && has(k, "st_ts") {
        k.append_streams(&[
            ("st_xs", Value::VecF64(SliceArc::from_vec(xs.clone()))),
            (
                "st_ts",
                Value::VecU64(SliceArc::from_vec(vec![cycle * 3, cycle * 3 + 1])),
            ),
        ])
        .map_err(|e| e.to_string())?;
    }
    // The shared stream: the scope appends, a fork appends and commits,
    // and another fork appends and is dropped, which the next read
    // applies (carried_folds.md §3.11).
    if has(k, "st_sh") {
        let f64s = |v: Vec<f64>| Value::VecF64(SliceArc::from_vec(v));
        k.append("st_sh", f64s(vec![cycle as f64 + 0.5]))
            .map_err(|e| e.to_string())?;
        let mut writer = k.fork();
        writer
            .append("st_sh", f64s(vec![cycle as f64 * 2.0]))
            .map_err(|e| e.to_string())?;
        writer.commit_write_throughs().map_err(|e| e.to_string())?;
        let mut dropped = k.fork();
        dropped
            .append("st_sh", f64s(vec![0.125, cycle as f64]))
            .map_err(|e| e.to_string())?;
        drop(dropped);
        if cycle == CYCLES - 1 {
            k.end_stream("st_sh").map_err(|e| e.to_string())?;
            let mut late = k.fork();
            late.append("st_sh", f64s(vec![1.0]))
                .map_err(|e| e.to_string())?;
        }
    }
    // The distributed stream: the scope appends, a fork appends and
    // commits, a kernel built under the scope appends and is dropped
    // (carried_folds.md §3.12).
    if has(k, "st_dx") {
        let f64s = |v: Vec<f64>| Value::VecF64(SliceArc::from_vec(v));
        k.append("st_dx", f64s(vec![cycle as f64 * 0.5]))
            .map_err(|e| e.to_string())?;
        let mut fork = k.fork();
        fork.append("st_dx", f64s(vec![1.25, cycle as f64]))
            .map_err(|e| e.to_string())?;
        fork.commit_write_throughs().map_err(|e| e.to_string())?;
        let program = polydat::dsl::compile(
            "input cycle: u64\n",
            &polydat::dsl::CompileOptions::default().engine(k.engine()),
        )
        .map_err(|e| e.to_string())?
        .into_program();
        let mut child =
            polydat::kernel::bind_under(&*k, program, &[]).map_err(|e| e.to_string())?;
        child
            .append("st_dx", f64s(vec![2.0 + cycle as f64]))
            .map_err(|e| e.to_string())?;
        drop(child);
    }
    if has(k, "st_rec") {
        k.append_columns(
            "st_rec",
            &[
                ("a", Value::VecF64(SliceArc::from_vec(xs))),
                (
                    "b",
                    Value::VecU64(SliceArc::from_vec(vec![cycle / 2, cycle / 2])),
                ),
            ],
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Every activation of every traversal of `k`, a few cycles of each,
/// each pulled output appended to `trace`.
fn traversals(k: &mut dyn Kernel, trace: &mut Vec<String>) -> Result<(), String> {
    for t in 0..k.traversals().len() {
        let stream = k.traverse(t)?;
        let outputs: Vec<String> = stream
            .traversal()
            .program
            .own_output_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        for a in 0..stream.len().min(4) {
            let mut act = stream.activation(a)?;
            for c in 0..act.cycle_count().min(3) {
                let kernel = act.cycle(c);
                for name in &outputs {
                    trace.push(format!("{t}/{a}/{c} {name}={:?}", kernel.pull(name)));
                }
            }
        }
    }
    Ok(())
}

/// What the checks of one program found.
#[derive(Default)]
struct Checked {
    failures: Vec<String>,
    /// Whether the program built and ran on the oracle.
    ran: bool,
    checks: Vec<&'static str>,
}

/// The round trip: `source` parses, its printed text parses to the
/// same tree, and that tree prints to the same text. `None` when the
/// source does not parse, with the parse error.
fn round_trip(source: &str, failures: &mut Vec<String>) -> Result<(), String> {
    let parsed = match std::panic::catch_unwind(|| parse(source)) {
        Ok(Ok(f)) => f,
        Ok(Err(e)) => return Err(e),
        Err(p) => {
            failures.push(format!(
                "the front end panicked: {}\n  source:\n{source}",
                panic_text(&p)
            ));
            return Ok(());
        }
    };
    let printed = match std::panic::catch_unwind(|| pp_file(&parsed)) {
        Ok(p) => p,
        Err(p) => {
            failures.push(format!(
                "the printer panicked: {}\n  source:\n{source}",
                panic_text(&p)
            ));
            return Ok(());
        }
    };
    match parse(&printed) {
        Ok(again) => {
            if shape(&again) != shape(&parsed) {
                failures.push(format!(
                    "parse(print(parse(src))) is not parse(src)\n  source:\n{source}\n  \
                     printed:\n{printed}\n  first:  {}\n  second: {}",
                    shape(&parsed),
                    shape(&again)
                ));
            }
            let reprinted = pp_file(&again);
            if reprinted != printed {
                failures.push(format!(
                    "the printer is not a fixed point\n  first:\n{printed}\n  second:\n{reprinted}"
                ));
            }
        }
        Err(e) => failures.push(format!(
            "the printed form does not parse: {e}\n  source:\n{source}\n  printed:\n{printed}"
        )),
    }
    Ok(())
}

/// Every check of a program that must build: the round trip, the
/// oracle's run, and with `sweep` every engine's. `may_be_none` says a
/// value of the program may be `None` ([`Form::may_be_none`]), and so
/// leaves pure native out of the comparison; every other program is
/// held to the oracle on pure native too.
fn check_builds(source: &str, sweep: bool, may_be_none: bool) -> (Checked, Option<Run>) {
    let mut checked = Checked::default();
    if let Err(e) = round_trip(source, &mut checked.failures) {
        checked.failures.push(format!(
            "a well-formed program does not parse: {e}\n  source:\n{source}"
        ));
        return (checked, None);
    }
    let want = match run_on(source, ORACLE) {
        Ok(Ok(run)) => run,
        Ok(Err(e)) => {
            checked.failures.push(format!(
                "the oracle refused a well-formed program: {e}\n  source:\n{source}"
            ));
            return (checked, None);
        }
        Err(p) => {
            checked
                .failures
                .push(format!("the oracle panicked: {p}\n  source:\n{source}"));
            return (checked, None);
        }
    };
    checked.ran = true;
    // A host reads a record's members by their dotted names, and only
    // of a record the program names: never of one the compiler made up
    // for a nested value (`k__anon_2.sum`).
    for name in &want.names {
        let record = name.split_once('.').map(|(r, _)| r);
        if !name.starts_with("__") && record.is_some_and(|r| r.contains("__")) {
            checked.failures.push(format!(
                "the output `{name}` carries a name the compiler made up\n  source:\n{source}"
            ));
        }
    }
    if !sweep {
        return (checked, Some(want));
    }
    checked
        .checks
        .push("every engine answers the oracle's values");
    // Pure native carries no `None` (engines.md §3.3): it is left out
    // only for a program whose values may be `None`, which a form says.
    // An output the oracle answers `None` for is one, so a form that
    // answers one and does not say so is the table's mistake.
    // A trace line is `<cycle> <name>=<value>`: the value is `None`, not
    // a list whose debug form names its empty first element.
    if !may_be_none && want.trace.iter().any(|t| t.ends_with("=None")) {
        checked.failures.push(format!(
            "the oracle answers `None`, and no form of the program says it may\n  \
             source:\n{source}"
        ));
    }
    for engine in engines().into_iter().skip(1) {
        if may_be_none && matches!(engine, Engine::PureNative(_)) {
            continue;
        }
        match run_on(source, engine) {
            Ok(Ok(got)) => {
                if got.names != want.names {
                    checked.failures.push(format!(
                        "{engine} answers other outputs than the oracle:\n  oracle: {:?}\n  \
                         {engine}: {:?}\n  source:\n{source}",
                        want.names, got.names
                    ));
                } else if got.trace != want.trace {
                    let diff: Vec<String> = want
                        .trace
                        .iter()
                        .zip(&got.trace)
                        .filter(|(a, b)| a != b)
                        .take(6)
                        .map(|(a, b)| format!("oracle {a} / {engine} {b}"))
                        .collect();
                    checked.failures.push(format!(
                        "{engine} answers other values than the oracle:\n  {}\n  source:\n{source}",
                        diff.join("\n  ")
                    ));
                }
            }
            Ok(Err(e)) => checked.failures.push(format!(
                "{engine} refused a program the oracle built: {e}\n  source:\n{source}"
            )),
            Err(p) => checked.failures.push(format!(
                "{engine} panicked on a program the oracle built: {p}\n  source:\n{source}"
            )),
        }
    }
    (checked, Some(want))
}

/// The sentence a refusal must be: no internal name, no Rust form, not
/// cryptic.
fn malformed(msg: &str) -> Option<String> {
    if cryptic(msg) {
        return Some("is cryptic".into());
    }
    if msg.contains("__") {
        return Some("names an internal node (`__`)".into());
    }
    rust_form(msg).map(|f| format!("shows a Rust form (`{f}`)"))
}

/// A program that must be refused with `needle`: by the oracle, and
/// with `sweep` by every engine with the oracle's sentence.
fn check_refused(source: &str, needle: &str, sweep: bool) -> Vec<String> {
    let mut failures = Vec::new();
    // A refused program that parses still round-trips.
    let _ = round_trip(source, &mut failures);
    let judge = |engine: Engine| match run_on(source, engine) {
        Ok(Ok(_)) => Err(format!(
            "{engine} built a program it must refuse with `{needle}`"
        )),
        Ok(Err(e)) => Ok(e),
        Err(p) => Err(format!("{engine} panicked on a refused program: {p}")),
    };
    let want = match judge(ORACLE) {
        Ok(e) => e,
        Err(f) => {
            failures.push(format!("{f}\n  source:\n{source}"));
            return failures;
        }
    };
    if !want.contains(needle) {
        failures.push(format!(
            "the refusal is not `{needle}`: {want}\n  source:\n{source}"
        ));
    }
    if let Some(why) = malformed(&want) {
        failures.push(format!("the refusal {why}: {want}\n  source:\n{source}"));
    }
    if sweep {
        for engine in engines().into_iter().skip(1) {
            match judge(engine) {
                Ok(e) if e == want => {}
                Ok(e) => failures.push(format!(
                    "{engine} refuses with another sentence than the oracle:\n  oracle: \
                     {want}\n  {engine}: {e}\n  source:\n{source}"
                )),
                Err(f) => failures.push(format!("{f}\n  source:\n{source}")),
            }
        }
    }
    failures
}

/// The written-out check: the program with each form that has a
/// hand-inlined equivalent replaced by it answers the same values on
/// the outputs it names, on the oracle.
fn check_inlined(plan: &Plan, n: u64, got: &Run) -> (Vec<String>, bool) {
    let mut failures = Vec::new();
    let mut any = false;
    let heads = ["", FN_HEAD, FOLD_HEAD, "", "", PRED_HEAD, STREAM_HEAD];
    for (i, form) in plan.forms().into_iter().enumerate() {
        let Some((by_hand, outputs)) = form.inlined else {
            continue;
        };
        any = true;
        let mut sections = plan.sections().to_vec();
        sections[i] = format!("{}{by_hand}", heads[i]);
        let source = assemble(plan, &sections, n, "");
        let want = match run_on(&source, ORACLE) {
            Ok(Ok(run)) => run,
            other => {
                failures.push(format!(
                    "the written-out form of `{}` did not run: {other:?}\n  source:\n{source}",
                    form.name
                ));
                continue;
            }
        };
        let pick = |run: &Run| -> Vec<String> {
            run.trace
                .iter()
                .filter(|t| {
                    outputs.iter().any(|o| {
                        t.split(' ')
                            .nth(1)
                            .is_some_and(|w| w.starts_with(&format!("{o}=")))
                    })
                })
                .cloned()
                .collect()
        };
        let (a, b) = (pick(got), pick(&want));
        if a != b || a.len() as u64 != outputs.len() as u64 * CYCLES {
            failures.push(format!(
                "`{}` answers otherwise than written out:\n  form:    {a:?}\n  by hand: {b:?}\n  \
                 written out:\n{source}",
                form.name
            ));
        }
    }
    (failures, any)
}

/// A byte-level mutation of `src`.
fn mutate(rng: &mut Rng, src: &str) -> String {
    let mut chars: Vec<char> = src.chars().collect();
    const INSERT: &[char] = &[
        '{', '}', '(', ')', '[', ']', ',', '.', '_', ':', '=', '-', '>', ' ', '\n', 'a', 's', '0',
        '"',
    ];
    const WORDS: &[&str] = &["_", " as ", "fn", "type ", "for ", ".m", "_ as x", "true"];
    for _ in 0..1 + rng.range(4) {
        if chars.is_empty() {
            break;
        }
        let at = rng.range(chars.len());
        match rng.range(5) {
            0 => {
                chars.remove(at);
            }
            1 => chars.insert(at, INSERT[rng.range(INSERT.len())]),
            2 => chars[at] = INSERT[rng.range(INSERT.len())],
            3 => {
                for (k, c) in WORDS[rng.range(WORDS.len())].chars().enumerate() {
                    chars.insert(at + k, c);
                }
            }
            _ => {
                let end = (at + 1 + rng.range(12)).min(chars.len());
                let slice: Vec<char> = chars[at..end].to_vec();
                for (k, c) in slice.into_iter().enumerate() {
                    chars.insert(end + k, c);
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// A mutant: no stage panics, a mutant that parses round-trips, and
/// every error is a sentence, which names no internal node unless the
/// mutant's own text does. A mutant may build and then fail when it
/// runs, as a program whose values only the run knows can (a strict zip
/// over a wire whose length differs from its sibling's): a traversal
/// that fails when it opens, or a node that fails when it is read, with
/// polydat's attribution of the node ([`Panicked::node_failure`]). That
/// failure is a sentence too, and every engine reports it with the
/// oracle's text.
fn check_mutant(source: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let mut trip = Vec::new();
    if round_trip(source, &mut trip).is_ok() {
        failures.extend(trip.into_iter().map(|f| format!("mutant: {f}")));
    }
    let sentence = |e: &str| {
        if source.contains("__") {
            cryptic(e).then(|| "is cryptic".to_string())
        } else {
            malformed(e)
        }
    };
    match run_on(source, ORACLE) {
        Err(p) if p.node_failure => {
            if let Some(why) = sentence(&p.text) {
                failures.push(format!(
                    "mutant: the run's failure {why}: {p}\n  source:\n{source}"
                ));
            }
            for engine in engines().into_iter().skip(1) {
                match run_on(source, engine) {
                    Err(q) if q.node_failure && q.text == p.text => {}
                    other => failures.push(format!(
                        "mutant: {engine} does not fail as the oracle does when it runs:\n  \
                         oracle: {p}\n  {engine}: {other:?}\n  source:\n{source}"
                    )),
                }
            }
        }
        Err(p) => failures.push(format!(
            "mutant: the oracle panicked: {p}\n  source:\n{source}"
        )),
        Ok(Err(e)) => {
            if let Some(why) = sentence(&e) {
                failures.push(format!("mutant: the error {why}: {e}\n  source:\n{source}"));
            }
        }
        Ok(Ok(_)) => {}
    }
    failures
}

/// Every check of one combination under `seed`.
fn check_plan(plan: Plan, seed: u64, sweep: bool) -> Checked {
    let n = 1 + seed % 6;
    let source = assemble(&plan, &plan.sections(), n, "");
    // A form whose `None` only `has_value` and `default_or` read leaves
    // the program on pure native (engines.md §3.3).
    let may_be_none = plan.forms().iter().any(|f| f.none && !f.presence);
    let (mut checked, run) = check_builds(&source, sweep, may_be_none);
    if let Some(run) = &run {
        let (failures, any) = check_inlined(&plan, n, run);
        checked.failures.extend(failures);
        if any {
            checked
                .checks
                .push("a form against its written-out equivalent");
        }
        if plan.refusal > 0 {
            let (tail, needle) = REFUSALS[plan.refusal - 1];
            let refused = assemble(&plan, &plan.sections(), n, tail);
            checked
                .failures
                .extend(check_refused(&refused, needle, sweep));
            checked
                .checks
                .push("the refused statement, by its sentence");
        }
    }
    let mutant = mutate(&mut Rng::new(seed ^ 0x5EED_F0F0), &source);
    checked.failures.extend(check_mutant(&mutant));
    checked
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Each form of every group, and each refusal, through the checks of a
/// combination on the oracle, the forms of the other groups taken in
/// turn: a table entry the compiler does not take fails here, in the
/// normal suite.
#[test]
fn every_form_and_refusal_holds_on_the_interpreter() {
    let dims = dimensions();
    let widest = dims.iter().map(|d| d.1).max().unwrap_or(1);
    let mut failures = Vec::new();
    for i in 0..widest {
        let v: Vec<usize> = dims.iter().map(|d| i % d.1).collect();
        let plan = Plan::of(&v);
        let checked = check_plan(plan, i as u64, false);
        if !checked.ran {
            failures.push(format!("{plan:?}: the program did not run"));
        }
        failures.extend(
            checked
                .failures
                .into_iter()
                .map(|f| format!("{plan:?}: {f}")),
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

/// The superfuzz's space: [`dimensions`] with each value named by its
/// form, operand or refusal. Every combination builds (each form reads
/// only the planned operand and its own names), so the space has no
/// rule and no predictor: every value is exercised wherever it is
/// placed. The groups interact through the one scope they share, and
/// the ones found interacting are covered three ways: a fold over a
/// stream beside a function passed by name and the fold group's own
/// forms (`function`, `fold`, `stream`, where a name passed by one
/// group reached a refusal of another's written names), and the
/// predicates and lists over the same records (`record`, `list`,
/// `predicate`).
fn space() -> super::common::superfuzz::Space {
    use super::common::superfuzz::Space;
    let names = |forms: &[Form]| forms.iter().map(|f| f.name).collect::<Vec<_>>();
    Space::new("superfuzz_statement_syntax", &dimensions())
        .names("record", names(RECORDS))
        .names("function", names(FUNCTIONS))
        .names("fold", names(FOLDS))
        .names("late", names(LATES))
        .names("list", names(LISTS))
        .names("predicate", names(PREDICATES))
        .names("operand", OPERANDS.iter().map(|o| o.0))
        .names("trivia", ["plain", "commented"])
        .names(
            "scope",
            ["none", "records in a body", "functions in a body"],
        )
        .names(
            "refusal",
            std::iter::once("none").chain(REFUSALS.iter().map(|r| r.1)),
        )
        .names("stream", names(STREAMS))
        .interacting(&["function", "fold", "stream"])
        .interacting(&["record", "list", "predicate"])
}

/// MANUAL — every dimension of the generator, by design: the covering
/// set of `common::superfuzz` (every pair, the interacting triples, and
/// the neighbours of each sole cover), or with `SUPERFUZZ_MODE=deep`
/// that set and random combinations after it:
///
/// ```text
/// cargo nextest run -p polydat --run-ignored only -E 'test(/superfuzz_statement_syntax/)' --no-capture
/// ```
#[test]
#[ignore = "manual superfuzz — the covering set by default; run with `--run-ignored only`"]
fn superfuzz_statement_syntax() {
    use super::common::superfuzz;
    let base = env_u64("FUZZ_SEED", 0x57A7_5EED);
    let seeds = superfuzz::seeds_per_combination();
    // Every combination sweeps the engines unless `FUZZ_ENGINE_SWEEP`
    // sets a stride over combinations; 0 turns the sweep off.
    let stride = env_u64("FUZZ_ENGINE_SWEEP", 1);
    superfuzz::cover(space().seeded(base), |c| {
        let plan = Plan::of(&c.values);
        let sweep = stride != 0 && c.index % stride == 0;
        let mut outcome = superfuzz::Outcome::default();
        for k in 0..seeds {
            let seed = superfuzz::seed_for(base, c.key, k);
            let checked = check_plan(plan, seed, sweep);
            outcome.effective |= checked.ran;
            outcome.violations.extend(
                checked
                    .failures
                    .into_iter()
                    .map(|f| format!("seed {seed:#x}: {f}")),
            );
            outcome.checks.extend(checked.checks);
        }
        outcome
    });
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Fuzz coverage for the `for` construct (for_traversal.md §2,
//! comprehension_forms.md).
//!
//! Two generators feed the front end:
//!
//! - **Well-formed programs.** A grammar-directed generator emits
//!   random `for` forms: producer bindings, inline traversals,
//!   traversals over producers and over derivations of them, nesting,
//!   every body statement kind, `where` predicates with `{name}`
//!   placeholders, `order` specs with every strategy in its bare,
//!   `/n` and keyword forms, chains of `where` and `order`, zip groups,
//!   unions written in brackets and as repeated names, and every
//!   source kind: literal ranges and lists, generator calls, ranges
//!   with computed bounds and steps written as placeholders and as bare
//!   names, alone and in an expression, names of the enclosing scope bare and as
//!   placeholders, constants the build knows, which every strategy
//!   orders, composed names, a cursor's `partitions` projection,
//!   a list computed per cycle by a list literal, a slice and a tail of
//!   a list wire (`xs[1..3]`, `xs[4..]`, `vec_tail(xs, 3)`), a record
//!   member's list, a placeholder or a bare name inside a source's
//!   expression beside another name (`vec_tail(xs, {n})`,
//!   `xs[{lo}..{hi}]`, `xs[lo..hi]`), and continuous intervals and
//!   measures. A zip group
//!   zips ranges, and where the plan's source is a list one, list
//!   wires, a slice and a list literal beside them
//!   (comprehension_forms.md §3.3). Invariants: lex and parse
//!   succeed, the element names match what was emitted, the
//!   pretty-printer round trips to a fixed point, the compiler lowers
//!   every form to a child program or producer entry, or errors in a
//!   sentence, and never panics, and the traversals run the same on
//!   every engine.
//! - **Mutated programs.** Random byte-level edits of well-formed
//!   programs. Invariants: no stage panics, and every error is a
//!   sentence rather than a leaked backtrace.
//!
//! Seeds and iteration counts follow the other fuzzers:
//! `FUZZ_SEED` and `FUZZ_ITERATIONS`.
//!
//! The `#[ignore]`d `superfuzz_for_syntax` enumerates the generator's
//! dimensions instead of drawing them:
//!
//! - `form`: the top-level form (producer, producer with a derived
//!   producer, traversal over a comprehension, over a producer, over a
//!   derived head);
//! - `depth`: the nesting depth 0 to 2. A nested `for` is generated as
//!   the outer one is, so with a source that reads the enclosing scope
//!   it reads a wire from outside its parent's body;
//! - `source`: the clause source kind, one of [`SOURCES`];
//! - `clause`: the clause shape, one of [`CLAUSES`] (a single
//!   variable, three zip forms, repeated names that group into
//!   sub-spaces, a bracketed union);
//! - `where`: the predicate shape, one of [`PREDICATES`];
//! - `cmp`: the comparison operator;
//! - `order`: no order, each of ten strategies bare and with `/n`,
//!   and each keyword form of [`KEYWORD_ORDERS`];
//! - `chain`: how the trailing modifiers chain, one of [`CHAINS`];
//! - `derive`: a derivation's clauses, one of [`DERIVES`];
//! - `body`: the nine body statement kinds, a `fold` and a stdlib
//!   reducer over a `for` expression among them;
//! - `trivia`: plain or commented layout;
//! - `refusal`: none, or one of [`REFUSALS`].
//!
//! A combination fixes each of those choices everywhere the generator
//! makes it, and the traversal nests to exactly the planned depth; the
//! remaining choices (names, literals, extra statements) come from the
//! combination's seed. Each combination's program goes through the
//! well-formed invariants, the engine sweep, and one mutation, and
//! through three checks the random generator's programs do not get:
//!
//! - **Each comprehension as an operand** ([`OPERAND_POSITIONS`]). The
//!   comprehension of each top-level form, with its planned `where`s
//!   and orders, is written as a `for` expression on either side of a
//!   binary operator, under `-`, `!`, a cast and a member access, as a
//!   call's argument and as a list's element, and each statement's
//!   printed form must parse to the same tree. A `for` expression's
//!   text runs to the end of its line, so the printer writes one that
//!   is an operand in parentheses; this holds it to that whatever the
//!   text ends in.
//! - **The tuples of the planned traversal** ([`Probe`]). Every tuple
//!   it dispenses is listed on the interpreter and on every other
//!   engine, and must be the same in the same order everywhere. Over a
//!   discrete space they are compared with those of the same clauses
//!   under all of the header's `where`s and none of its orders: an
//!   order chain with no truncation dispenses exactly that multiset,
//!   and a truncated one a part of it, with no tuple more often than
//!   the unordered space holds it, and the count the truncation asks
//!   for where that is a count of tuples. A continuous space sampled
//!   to a count dispenses that count. An order written in keyword form
//!   dispenses what its `/n` form does. A strategy other than `lex`
//!   needs an index function of its input, so a space that has none
//!   (a wire, a computed range, a projection, a zip beside another
//!   clause) takes `lex` in the planned order's form and truncation,
//!   and the strategy's refusal of such a space is among
//!   [`REFUSALS`].
//! - **A refusal.** When the program compiles, the combination's
//!   refused statement is placed in the body of its innermost planned
//!   traversal, and every engine must then refuse the program with the
//!   message the statement earns.
//!
//! The combinations are chosen by design ([`for_space`] and
//! `common::superfuzz`): every pair of values of two dimensions in a
//! program that exercises both, every triple of `source`, `order` and
//! `body` and of `source`, `clause` and `order`, and a neighbour of each
//! combination that is the only cover of one, with the pairs no program
//! can hold excluded by rule and the generator's own record of what it
//! wrote (`cmp`, `order`, `derive`) telling the design what each
//! program exercises. That covering set is the default run; it fails on
//! a value, pair or triple it could not make effective, by name.
//! `SUPERFUZZ_MODE=deep` (or a `SUPERFUZZ_MAX_COMBINATIONS` or
//! `SUPERFUZZ_MAX_SECONDS` budget) adds random combinations after it,
//! and `SUPERFUZZ_FOCUS=source=<new kind>` runs one value against the
//! covering set of everything else, which is what a change adding a
//! source kind, an order or a refusal should run.
//! `SUPERFUZZ_SEEDS` is the number of seeds run per combination
//! (default 1), `FUZZ_SEED` is the base seed, and `FUZZ_ENGINE_SWEEP`
//! is the stride over combinations of the engine sweep (default 1,
//! every combination; 0 turns it off).

use polydat::dsl::ast::{Expr, ForSourceKind, PolydatFile, Statement};
use polydat::dsl::pprint::pp_file;
use polydat::kernel::Kernel as _;

// ---------------------------------------------------------------------------
// PRNG (splitmix64, same as fuzz_type_adapters)
// ---------------------------------------------------------------------------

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
    fn coin(&mut self, pct: usize) -> bool {
        self.range(100) < pct
    }
    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.range(items.len())]
    }
}

// ---------------------------------------------------------------------------
// Well-formed program generator
// ---------------------------------------------------------------------------

/// What an element is to a body that reads it, which decides the
/// expressions a body may put it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A whole number.
    U64,
    /// A float.
    F64,
    /// A word.
    Str,
    /// A token of a string wire that reads as a number, typed `dyn`:
    /// it converts for a numeric reader and for a string one.
    DynNum,
    /// A token of a string wire that is a word, typed `dyn`: a numeric
    /// reader fails on it, so a body reads it only as text.
    DynWord,
    /// A cursor partition.
    Part,
}

/// One element a comprehension dispenses.
#[derive(Clone, Debug)]
struct Elem {
    name: String,
    kind: Kind,
}

/// What an order's parameter truncates by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// No parameter: the order is a permutation of its input.
    None,
    /// A count of tuples.
    Count,
    /// A count of strata, each of however many tuples it holds.
    Strata,
    /// A count of tuples taken shell by shell (`shells/n`).
    Depth,
}

/// One `order` clause as written.
#[derive(Clone, Debug)]
struct OrderUse {
    /// The text after `order `.
    text: String,
    cut: Cut,
    /// The parameter, when `cut` is not [`Cut::None`].
    n: usize,
    /// The `/n` form that dispenses the same tuples, for a keyword
    /// form that has one.
    terse: Option<String>,
}

/// A trailing modifier of a comprehension.
#[derive(Clone, Debug)]
enum Mod {
    Where(String),
    Order(OrderUse),
}

/// The text of a modifier chain, each modifier led by a space.
fn mods_text(mods: &[Mod]) -> String {
    mods.iter()
        .map(|m| match m {
            Mod::Where(p) => format!(" where {p}"),
            Mod::Order(o) => format!(" order {}", o.text),
        })
        .collect()
}

/// A generated comprehension: its clauses, its trailing modifiers in
/// source order, and the elements it dispenses, in declaration order.
/// For a derivation, the clauses are the base's and the modifiers are
/// the base's followed by the derivation's own.
#[derive(Clone, Debug)]
struct Comp {
    /// The clause list, or a bracketed union of clause lists.
    clauses: String,
    mods: Vec<Mod>,
    elems: Vec<Elem>,
    /// Whether a clause is continuous, so the space has no tuples
    /// until an order samples it.
    continuous: bool,
    /// Whether the clauses have a closed-form index function, which
    /// every strategy but `lex` needs of its input (V4).
    indexed: bool,
}

impl Comp {
    fn text(&self) -> String {
        format!("{}{}", self.clauses, mods_text(&self.mods))
    }
    fn names(&self) -> Vec<String> {
        self.elems.iter().map(|e| e.name.clone()).collect()
    }
}

/// One clause of a comprehension, or the two clauses a source that
/// reads an earlier element needs.
#[derive(Clone, Debug)]
struct Unit {
    text: String,
    elems: Vec<Elem>,
    /// Tuples the unit contributes, as far as the text says.
    size: usize,
    continuous: bool,
    /// Index into [`SOURCES`], unused by a zip group.
    source: usize,
    /// The zip form of a zip group: 0 parenthesized, 1 `zip_truncate`,
    /// 2 `zip_cycle`.
    zip: Option<usize>,
    /// Whether a zip group zips a list wire, whose count the build does
    /// not know, so the group has no index function.
    lists: bool,
}

struct Gen {
    rng: Rng,
    counter: usize,
    /// Producer wires bound so far at the current scope depth, each
    /// with its comprehension, usable by `for <producer> { ... }` and
    /// by derivations.
    producers: Vec<(String, Comp)>,
    /// The superfuzz's fixed choices, or `None` for the random
    /// generator.
    plan: Option<ForPlan>,
    /// The top-level declarations the sources drawn so far read, as
    /// bits of [`DECLS`].
    needs: u32,
    /// A refused statement to place in the innermost planned body.
    inject: Option<&'static str>,
    /// The planned traversal's header, for [`Probe`].
    probed: Option<Probed>,
    /// The constructs the program holds whose form a dimension fixes,
    /// as bits: [`USED_ORDER`], [`USED_DERIVE`], [`USED_CMP`].
    used: u32,
}

/// An order written as the plan's strategy, not as the `lex` a space
/// with no index function takes in its place; or no order, under a
/// plan of none.
const USED_ORDER: u32 = 1;
/// A derivation of a producer.
const USED_DERIVE: u32 = 1 << 1;
/// A comparison in a predicate.
const USED_CMP: u32 = 1 << 2;

/// One combination of the superfuzz's dimensions. Each field fixes a
/// choice the random generator otherwise draws, everywhere it draws
/// it, so the value is present in the program whenever the construct
/// is.
#[derive(Clone, Copy, Debug)]
struct ForPlan {
    /// Index into [`FORMS`].
    form: usize,
    /// Nesting of `for` blocks under the planned traversal,
    /// `0..=MAX_DEPTH`.
    depth: usize,
    /// Index into [`SOURCES`].
    source: usize,
    /// Index into [`CLAUSES`].
    clause: usize,
    /// Index into [`PREDICATES`].
    predicate: usize,
    /// Index into [`CMP`].
    cmp: usize,
    /// 0 no `order`, then each of [`STRATEGIES`] bare, each with a
    /// `/n` parameter, and each of [`KEYWORD_ORDERS`].
    order: usize,
    /// Index into [`CHAINS`].
    chain: usize,
    /// Index into [`DERIVES`].
    derive: usize,
    /// Index into [`BODY_KINDS`].
    body: usize,
    /// 0 plain layout, 1 comments, a tight brace, and a spaced comma.
    trivia: usize,
    /// 0 no refusal, else `REFUSALS[refusal - 1]`.
    refusal: usize,
}

/// The planned top-level form: a producer binding, a producer and a
/// derived producer (each followed by a traversal over a
/// comprehension), a traversal over a comprehension, a traversal over
/// a producer, and a traversal over a derived head.
const FORMS: &[&str] = &[
    "producer",
    "producer+derived",
    "traversal",
    "traversal over producer",
    "traversal over derived head",
];

/// Clause source kinds, as arms of [`Gen::source_unit`].
const SOURCES: &[&str] = &[
    "a short literal range",
    "a list of integers",
    "a list of words",
    "partitions(spec, extent)",
    "partitions(percent spec)",
    "a longer literal range",
    "a list of floats",
    "a range with computed bounds, {lo}..{hi}",
    "a range with a computed step",
    "a list mixing integers and floats",
    "a u64 wire of the enclosing scope, bare",
    "a u64 wire of the enclosing scope, as {name}",
    "a string wire of numbers, bare or as {name}",
    "a string wire of words, bare or as {name}",
    "a composed name, {limit_{k}}, after the clause that binds k",
    "cursor.partitions of a cursor with a literal `over`",
    "cursor.partitions of a cursor with no `over`",
    "cursor.partitions of a cursor with a computed spec and extent",
    "a continuous interval",
    "the measure uniform01()",
    "a measure with parameters, some restricted with `on`",
    "a range whose bound reads the clause before it",
    "a list of quoted strings: multi-byte text, keywords, commas, brackets, escaped quotes",
    "a range whose bounds and step are bare names of the enclosing scope, fzlo..fzhi",
    "a range whose bare bound reads the clause before it",
    "a const the build knows, a string of numbers or a range's bound, bare or as {name}",
    "a list computed per cycle by a list literal, bare, as {name} or written in place",
    "a slice or a tail of a list wire: xs[1..3], xs[4..], xs[..=1], xs[2..99], vec_tail(xs, 3)",
    "a record member's list, whole and sliced",
    "a placeholder or a bare name inside an expression beside a list wire: vec_tail(xs, {n}), xs[{lo}..{hi}], xs[lo..hi], vec_tail(xs[{lo}..], {n} - 1)",
];
/// The source kinds over lists ([`SOURCES`] 26 to 29): where the
/// plan's source is one, a zip group zips list wires too.
const LIST_SOURCES: std::ops::RangeInclusive<usize> = 26..=29;

/// Strings a quoted source and a predicate's literal write, as the
/// program text writes them: multi-byte characters, the keywords a
/// comprehension splits at (` where `, ` order `, ` in `, ` on `),
/// commas, brackets, and escaped quotes of both kinds. Each is one
/// string to every scanner of the comprehension text (polydat_grammar.md
/// §16.2), so the list's length is its count of tuples.
const QUOTED: &[&str] = &[
    "\"é\"",
    "\"naïve\"",
    "\"日本\"",
    "'ü on ß'",
    "\"a where b\"",
    "\"x order lex/1\"",
    "\"p, q in r\"",
    "\"[br](x\"",
    "\"q\\\"r\"",
    "'it\\'s'",
];

/// Clause shapes: a single variable, the three zip forms, a flat list
/// that repeats its names (a union of cartesians), and a bracketed
/// union.
const CLAUSES: &[&str] = &[
    "single",
    "zip (..)",
    "zip_truncate",
    "zip_cycle",
    "repeated names",
    "bracketed union",
];
const REPEATED: usize = 4;
const UNION: usize = 5;
/// The source kinds with a closed-form index function: the literal
/// ranges and lists, and the continuous sources, which a sampling
/// order indexes.
///
/// A source over constants the build knows counts as it evaluates
/// there (comprehension_forms.md §10.7.7), so it is indexed too.
const INDEXED: &[usize] = &[0, 1, 2, 5, 6, 9, 18, 19, 20, 22, CONST_SOURCE];
/// The source kind over constants the build knows.
const CONST_SOURCE: usize = 25;

/// `where` shapes: none, one comparison, two joined by `&&`, two by
/// `||`, a comparison against a wire of the enclosing scope, and a bare
/// operand, an element or that wire alone or negated, read for its truth
/// by the language's one rule (polydat_grammar.md §7.2) whatever its
/// kind: a word, a number, a token typed `dyn`, a partition; and a
/// comparison against a member of a record of the enclosing scope
/// through the placeholder of its path, `{fzrec.n}`, beside the same
/// comparison written with the member's wire, `{fzrec__n}`.
const PREDICATES: &[&str] = &[
    "none",
    "cmp",
    "&&",
    "||",
    "against an outer wire",
    "a bare operand",
    "against an outer record's member, as its path and as its wire",
];

/// How the trailing modifiers chain. `w` is a `where` and `o` an
/// `order`; a bracketed part is present when the `where` or `order`
/// dimension says so, and the rest always.
const CHAINS: &[&str] = &["[w] [o]", "w w [o]", "[w] o w", "[w] o o", "w o w o"];

/// Derivation shapes: `where`, `order`, both, both over a base that
/// has a `where` of its own, a derivation of a derivation, and the
/// chained modifiers a derivation takes as an inline comprehension
/// does (comprehension_forms.md §7.2 F1): two `where`s, and a `where`
/// after an `order`.
const DERIVES: &[&str] = &[
    "where",
    "order",
    "where order",
    "where order, base has a where",
    "derivation of a derivation",
    "where where",
    "order where",
];
const DERIVE_OVER_WHERE: usize = 3;
const DERIVE_CHAIN: usize = 4;

/// The modifiers [`Gen::derivation`] writes for a derivation shape of
/// [`DERIVES`]: `where` (0), `order` (1), both (2, which the shapes over
/// a base with a `where` and a derivation of a derivation write too),
/// two `where`s (3), and `order` then `where` (4).
fn derive_which(shape: usize) -> usize {
    match shape {
        0 | 1 => shape,
        5 => 3,
        6 => 4,
        _ => 2,
    }
}

/// The deepest `for` nesting the generator emits.
const MAX_DEPTH: usize = 2;
/// Body statement kinds, as arms of [`Gen::body_statement_kind`]: hash,
/// string, extern, const, cursor, producer binding, `mod`, a `fold`
/// over a `for` expression with a partial-application step, and a
/// stdlib reducer, whose `source` parameter has the comprehension type
/// `for`, with a hole in its map. A nested traversal is the depth
/// dimension.
const BODY_KINDS: &[usize] = &[0, 2, 3, 4, 5, 6, 8, 9, 10, 11];

const STRATEGIES: &[&str] = &[
    "lex",
    "reverse_lex",
    "diagonal",
    "antidiagonal",
    "extrema",
    "shells",
    "halton",
    "sobol",
    "lhs",
    "shuffle",
];

/// Keyword order forms: the text with `{n}` and `{s}` for the
/// parameter and the seed, what the parameter truncates by, and the
/// `/n` form that dispenses the same tuples where there is one.
const KEYWORD_ORDERS: &[(&str, Cut, Option<&str>)] = &[
    ("lex(count={n})", Cut::Count, Some("lex/{n}")),
    (
        "reverse_lex(count={n})",
        Cut::Count,
        Some("reverse_lex/{n}"),
    ),
    ("diagonal(count={n})", Cut::Count, Some("diagonal/{n}")),
    (
        "antidiagonal(count={n})",
        Cut::Count,
        Some("antidiagonal/{n}"),
    ),
    ("extrema(strata={n})", Cut::Strata, Some("extrema/{n}")),
    ("shells(depth={n})", Cut::Depth, Some("shells/{n}")),
    (
        "shells(origin=outer, depth={n})",
        Cut::Depth,
        Some("shells/{n}"),
    ),
    ("shells(origin=outer)", Cut::None, None),
    ("halton(count={n})", Cut::Count, Some("halton/{n}")),
    ("sobol(count={n})", Cut::Count, Some("sobol/{n}")),
    ("shuffle(count={n}, seed={s})", Cut::Count, None),
    ("shuffle(seed={s})", Cut::None, None),
    ("lhs(count={n}, seed={s})", Cut::Count, None),
    ("lhs(seed={s})", Cut::None, None),
    (
        "space_filling(halton, count={n})",
        Cut::Count,
        Some("halton/{n}"),
    ),
    (
        "space_filling(sobol, count={n})",
        Cut::Count,
        Some("sobol/{n}"),
    ),
    ("space_filling(lhs, count={n}, seed={s})", Cut::Count, None),
];
/// `order` shapes: none, each strategy bare, each with `/n`, each
/// keyword form.
const ORDERS: usize = 1 + 2 * STRATEGIES.len() + KEYWORD_ORDERS.len();

const CMP: &[&str] = &["==", "!=", "<", ">", "<=", ">="];
const WORDS: &[&str] = &["load", "verify", "read", "warm", "cold"];

/// Top-level declarations a source reads, each emitted when a source
/// of the program needs it: the bit, and the lines.
const DECLS: &[(u32, &str)] = &[
    (
        NEED_RANGE,
        "extern fzlo: u64 = 2\nextern fzhi: u64 = 7\nextern fzstep: u64 = 2",
    ),
    (NEED_REF, "extern fzn: u64 = 4"),
    (NEED_NUMS, "extern fznums: str = \"3, 1, 2\""),
    (NEED_WORDS, "extern fzwords: str = \"load, read, warm\""),
    (
        NEED_LIMITS,
        "extern fzlimit_a: u64 = 5\nextern fzlimit_b: u64 = 9",
    ),
    (NEED_ROWS, "cursor fzrows = range(0, 12) over \"*/4\""),
    (NEED_ALL, "cursor fzall = range(0, 9)"),
    (
        NEED_COMPUTED,
        "extern fztotal: u64 = 20\nextern fzspec: str = \"25%,25%,*\"\n\
         cursor fzcomp = range(2, fztotal) over fzspec",
    ),
    (NEED_CAP, "extern fzcap: u64 = 6"),
    (NEED_CONSTS, "const fzcn := 4\nconst fzcnums := \"3, 1, 2\""),
    (
        NEED_LISTS,
        "extern fzvals: vec_u64 = [5, 6, 7, 8, 9, 10]\n\
         fzlist := [vec_len(fzvals), fzvals[0] + 1, 3]\n\
         fzpair(xs: vec_u64, n: u64) -> (xs: vec_u64, n: u64) := {\n    xs := xs\n    n := n\n}\n\
         fzrec := fzpair(fzvals[1..4], 3)",
    ),
];
const NEED_RANGE: u32 = 1;
const NEED_REF: u32 = 1 << 1;
const NEED_NUMS: u32 = 1 << 2;
const NEED_WORDS: u32 = 1 << 3;
const NEED_LIMITS: u32 = 1 << 4;
const NEED_ROWS: u32 = 1 << 5;
const NEED_ALL: u32 = 1 << 6;
const NEED_COMPUTED: u32 = 1 << 7;
const NEED_CAP: u32 = 1 << 8;
const NEED_CONSTS: u32 = 1 << 9;
const NEED_LISTS: u32 = 1 << 10;

/// Statements the compiler refuses, each with a part of the message it
/// must be refused with. A statement is placed in a traversal body of
/// a program that compiles without it.
const REFUSALS: &[(&str, &str)] = &[
    // An order's keyword arguments are checked.
    (
        "for fzr in 1..9 order lex(bogus=3) {\n    fzq := hash(fzr)\n}",
        "order lex: takes no 'bogus' argument; it takes count",
    ),
    (
        "for fzr in 1..9 order extrema(count=3) {\n    fzq := hash(fzr)\n}",
        "order extrema: takes no 'count' argument; it takes strata",
    ),
    (
        "for fzr in 1..9 order shuffle(seed=abc) {\n    fzq := hash(fzr)\n}",
        "order shuffle: seed takes a whole number, got 'abc'",
    ),
    (
        "for fzr in 1..9 order lhs(count=many) {\n    fzq := hash(fzr)\n}",
        "order lhs: count takes a whole number, got 'many'",
    ),
    (
        "for fzr in 1..9 order halton(count=3, seed=4) {\n    fzq := hash(fzr)\n}",
        "order halton: takes no seed",
    ),
    (
        "for fzr in 1..9 order space_filling(sobol, count=4, seed=1) {\n    fzq := hash(fzr)\n}",
        "order space_filling: takes no seed",
    ),
    (
        "for fzr in 1..9 order shells(origin=middle) {\n    fzq := hash(fzr)\n}",
        "order shells: unknown origin 'middle'",
    ),
    (
        "for fzr in 1..9, fzs in 1..9 order shells(origin=center, depth=3) {\n    fzq := hash(fzr)\n}",
        "order shells: unknown origin 'center' — the only origin is outer",
    ),
    (
        "for fzr in 1..9, fzs in 1..9 order shells(origin=corner) {\n    fzq := hash(fzr)\n}",
        "order shells: unknown origin 'corner' — the only origin is outer",
    ),
    (
        "for fzr in 1..9 order zigzag {\n    fzq := hash(fzr)\n}",
        "unknown strategy 'zigzag'",
    ),
    (
        "fzbad := for fzr in 1..9 order shuffle(count=3, sed=7)",
        "order shuffle: takes no 'sed' argument; it takes count, seed",
    ),
    // A name nothing binds, a predicate's bare word or `{name}`, a
    // range's bound or a generator's argument, is refused under every
    // pragma, in a traversal, a producer and a `fold`'s source alike
    // (comprehension_forms.md §5 V3).
    (
        "for fzr in 1..9 where {fzr} > fznosuch {\n    fzq := hash(fzr)\n}",
        "V3: `fznosuch` read by predicate `{fzr} > fznosuch` is bound neither by the \
         comprehension nor by the scope it is evaluated in",
    ),
    (
        "fzbad := for fzr in 1..9 where {fzr} > fznosuch",
        "V3: `fznosuch` read by predicate `{fzr} > fznosuch` is bound neither by the \
         comprehension nor by the scope it is evaluated in",
    ),
    (
        "fzq := fold(for fzi in 0..3 where {fzi} > fznosuch, u64_add(_, _), 0)",
        "V3: `fznosuch` read by predicate `{fzi} > fznosuch` is bound neither by the \
         comprehension nor by the scope it is evaluated in",
    ),
    (
        "pragma strict\nfor fzr in 1..9 where {fzr} > {fznosuch} {\n    fzq := hash(fzr)\n}",
        "V3: `fznosuch` read by predicate `{fzr} > {fznosuch}` is bound neither",
    ),
    (
        "for fzr in 1..9 where {fzr} > {fzrr} {\n    fzq := hash(fzr)\n}",
        "V3: `fzrr` read by predicate `{fzr} > {fzrr}` is bound neither by the comprehension \
         nor by the scope it is evaluated in; did you mean `{fzr}`?",
    ),
    (
        "fzbad := for fzr in 0..fznosuch",
        "V3: `fznosuch` read by clause 'fzr' in `0..fznosuch` is bound neither",
    ),
    (
        "for fzr in pow2({fznosuch}) {\n    fzq := hash(fzr)\n}",
        "V3: `fznosuch` read by clause 'fzr' in `pow2({fznosuch})` is bound neither",
    ),
    (
        "fzq := fold(for fzi in 0..{fznosuch}, u64_add(_, _), 0)",
        "V3: `fznosuch` read by clause 'fzi' in `0..{fznosuch}` is bound neither",
    ),
    // A predicate expression the build cannot build over its operands'
    // types is refused when the comprehension is built
    // (comprehension_forms.md §10.7.0): an unknown function, a type
    // error, and a division by a written `0`; and a predicate that is
    // no expression. Each in a `for` statement, a producer a `fold`
    // reads and a `fold`'s source.
    (
        "for fzr in 1..9 where nosuch({fzr}) > 1 {\n    fzq := hash(fzr)\n}",
        "predicate `nosuch({fzr}) > 1`: unknown function: 'nosuch' in 'nosuch({fzr})'",
    ),
    (
        "fzbad := for fzr in 1..9 where nosuch({fzr}) > 1\nfzq := fold(fzbad, u64_add(_, _), 0)",
        "predicate `nosuch({fzr}) > 1`: unknown function: 'nosuch' in 'nosuch({fzr})'",
    ),
    (
        "fzq := fold(for fzi in 0..3 where nosuch({fzi}) > 1, u64_add(_, _), 0)",
        "predicate `nosuch({fzi}) > 1`: unknown function: 'nosuch' in 'nosuch({fzi})'",
    ),
    (
        "for fzr in 1..9 where {fzr} + -1 > 0 {\n    fzq := hash(fzr)\n}",
        "`({fzr} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "fzbad := for fzr in 1..9 where {fzr} + -1 > 0\nfzq := fold(fzbad, u64_add(_, _), 0)",
        "`({fzr} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "fzq := fold(for fzi in 0..3 where {fzi} + -1 > 0, u64_add(_, _), 0)",
        "`({fzi} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        "for fzr in 1..9 where {fzr} / 0 > 1 {\n    fzq := hash(fzr)\n}",
        "predicate `{fzr} / 0 > 1`: '{fzr} / 0' is refused",
    ),
    (
        "fzbad := for fzr in 1..9 where {fzr} / 0 > 1\nfzq := fold(fzbad, u64_add(_, _), 0)",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        "fzq := fold(for fzi in 0..3 where {fzi} / 0 > 1, u64_add(_, _), 0)",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        "for fzr in 1..9 where {fzr} ++ 1 {\n    fzq := hash(fzr)\n}",
        "the predicate `{fzr} ++ 1` is no expression: expected expression, got `+`",
    ),
    (
        "fzbad := for fzr in 1..9 where {fzr} ++ 1",
        "the predicate `{fzr} ++ 1` is no expression: expected expression, got `+`",
    ),
    (
        "fzq := fold(for fzi in 0..3 where {fzi} ++ 1, u64_add(_, _), 0)",
        "the predicate `{fzi} ++ 1` is no expression: expected expression, got `+`",
    ),
    // A record member's placeholder the record lacks, or whose base is
    // no record, names what the record has and what the base is.
    (
        "fzdc := date_components(cycle)\nfzbad := for fzr in 1..9 where {fzr} > {fzdc.nope}\n\
         fzq := fold(fzbad, u64_add(_, _), 0)",
        "predicate placeholder `{fzdc.nope}`: `fzdc` has members `year`, `month`, `day`, \
         `hour`, `minute`, `second`, `millis`, and no member `nope`",
    ),
    (
        "fzone := cycle + 1\nfzq := fold(for fzi in 0..3 where {fzi} > {fzone.n}, u64_add(_, _), 0)",
        "predicate placeholder `{fzone.n}`: `fzone` is neither a record nor a cursor in this \
         scope, so it has no `n`",
    ),
    // A doubled `where` has no predicate.
    (
        "for fzr in 1..9 where where {fzr} > 1 {\n    fzq := hash(fzr)\n}",
        "`where` with no predicate after it",
    ),
    // A continuous source needs a sampling order with a count (V8).
    (
        "for fzx in 0.0..1.0 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "V8: continuous source: it has no tuples to dispense until it is sampled",
    ),
    (
        "for fzr in 1..3, fzx in 0.0..1.0 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "V8",
    ),
    (
        "for fzx in 0.0..1.0 order halton {\n    fzq := f64_add(fzx, 0.0)\n}",
        "V8",
    ),
    (
        "for fzx in 0.0..1.0 order lex/3 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "V8",
    ),
    // A measure is written as a call, with its own parameters.
    (
        "for fzx in uniform01 order halton/3 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "`uniform01` is the name of a measure, and a measure is written as a call: write `uniform01()`",
    ),
    (
        "for fzx in normal on 0.0..1.0 order halton/3 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "`normal` is the name of a measure, and a measure is written as a call",
    ),
    (
        "for fzx in normal(1) order halton/3 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "the measure `normal` takes 2 parameters (mean, stddev)",
    ),
    (
        "for fzx in uniform01(3) order halton/3 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "the measure `uniform01` takes no parameters",
    ),
    // `sobol` covers 13 axes.
    (
        "for a1 in 0..2, a2 in 0..2, a3 in 0..2, a4 in 0..2, a5 in 0..2, a6 in 0..2, \
         a7 in 0..2, a8 in 0..2, a9 in 0..2, a10 in 0..2, a11 in 0..2, a12 in 0..2, \
         a13 in 0..2, a14 in 0..2 order sobol/4 {\n    fzq := hash(a1)\n}",
        "sobol covers at most 13 axes; the input has 14",
    ),
    // A strategy that needs an index function, a cartesian, or a
    // discrete space, over an input that is none.
    (
        "extern fzw: u64 = 4\nfor fzr in fzw order shuffle {\n    fzq := hash(fzr)\n}",
        "V4: strategy `Shuffle` cannot take this input: input has no closed-form index function",
    ),
    (
        "for fzr in 1..4, fzs in 0..(1 + {fzr}) order reverse_lex {\n    fzq := hash(fzs)\n}",
        "V4: strategy `ReverseLex` cannot take this input: input has no closed-form index function",
    ),
    (
        "for (fza, fzb) in (0..3, 0..3), fzr in 1..3 order halton/2 {\n    fzq := hash(fzr)\n}",
        "V4: strategy `Halton` cannot take this input: input has no closed-form index function",
    ),
    (
        "for [ for fzr in 1..4, for fzr in 6..9 ] order shells {\n    fzq := hash(fzr)\n}",
        "shells requires a cartesian input; got union",
    ),
    (
        "for fzx in 0.0..1.0 order shells/2 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "shells does not accept continuous input",
    ),
    (
        "for fzx in 0.0..1.0, fzx in 2.0..3.0 order halton/2 {\n    fzq := f64_add(fzx, 0.0)\n}",
        "union children must all be discrete; a continuous source was found",
    ),
    // A cursor's projections.
    (
        "for fzp in fznocursor.partitions {\n    fzq := start_of(fzp)\n}",
        "`fznocursor` is neither a record nor a cursor in this scope, so it has no `partitions`",
    ),
    (
        "fzq := partition_count(fznocursor.partitions)",
        "`fznocursor` is neither a record nor a cursor in this scope",
    ),
    (
        "cursor fzext = until_elapsed(10, 5)\nfzq := partition_count(fzext.partitions)",
        "cursor `fzext` is an extending cursor",
    ),
    (
        "cursor fzown = range(0, 10)\nfor fzp in fzown.bogus {\n    fzq := start_of(fzp)\n}",
        "cursor `fzown` has no projection `bogus`",
    ),
    (
        "cursor fzown = range(0, 10)\nfor fzp in subdivide(fzown.partitions, 2) {\n    fzq := start_of(fzp)\n}",
        "the projection `fzown.partitions` of the cursor `fzown` is read inside a source expression",
    ),
    // Retired type keywords, and a name that is no type.
    (
        "extern fzt: String = \"x\"",
        "`String` is no longer a type keyword; write `str`",
    ),
    (
        "extern fzt: Str = \"x\"",
        "`Str` is no longer a type keyword; write `str`",
    ),
    (
        "extern fzt: Json = \"x\"",
        "`Json` is no longer a type keyword; write `json`",
    ),
    (
        "extern fzt: Ext = \"x\"",
        "`Ext` is no longer a type keyword; write `ext`",
    ),
    ("extern fzt: bogus = 3", "`bogus` is not a type keyword"),
    // A fold's source, a `for` parameter's argument, and a per-cycle
    // value into a constant parameter of a fold's map.
    (
        "fzq := fold(3, u64_add(_, _), 0)",
        "`fold`: its source `3` is no comprehension",
    ),
    (
        "fzq := mean_of(3, map: to_f64(_))",
        "its parameter `source` is the comprehension type `for`, and `3` is no comprehension",
    ),
    (
        "fzq := fold(for fzi in 0..3, u64_add(_, _), 0, map: shuffle(_, size: cycle))",
        "shuffle: size takes a value fixed for the kernel's life",
    ),
];

/// The tuples a generated comprehension holds before it stops taking
/// clauses, so that a traversal's tuples can be listed whole: the next
/// clause multiplies them by at most 24, and a union's members add.
const MAX_TUPLES: usize = 40;

impl Gen {
    fn new(seed: u64) -> Self {
        Gen {
            rng: Rng::new(seed),
            counter: 0,
            producers: Vec::new(),
            plan: None,
            needs: 0,
            inject: None,
            probed: None,
            used: 0,
        }
    }

    fn planned(seed: u64, plan: ForPlan) -> Self {
        Gen {
            plan: Some(plan),
            ..Gen::new(seed)
        }
    }

    /// A planned generator that also places `REFUSALS[refusal - 1]` in
    /// the innermost planned body. It draws nothing for the statement,
    /// so the rest of the program is the one [`Gen::planned`] makes.
    fn refusing(seed: u64, plan: ForPlan) -> Self {
        Gen {
            inject: plan.refusal.checked_sub(1).map(|r| REFUSALS[r].0),
            ..Gen::planned(seed, plan)
        }
    }

    fn name(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}{}", self.counter)
    }

    fn cmp(&mut self) -> &'static str {
        self.used |= USED_CMP;
        match self.plan {
            Some(p) => CMP[p.cmp],
            None => self.rng.pick(CMP),
        }
    }

    /// A trivia choice: the plan's, or a coin at `pct`.
    fn trivia(&mut self, pct: usize) -> bool {
        match self.plan {
            Some(p) => p.trivia == 1,
            None => self.rng.coin(pct),
        }
    }

    /// An `order` clause. `always` asks for one even where the plan
    /// says none, as a derived head with an order clause does; it is
    /// then `lex`.
    ///
    /// Every strategy but `lex` needs an index function of its input,
    /// and refuses one that has none (V4, which [`REFUSALS`] holds).
    /// So that a space without one still runs, its order is written
    /// as `lex` in the planned order's form, bare, `/n` or keyword,
    /// with the planned truncation. The random generator also writes
    /// the refused order now and then.
    fn order_use(&mut self, always: bool, indexed: bool) -> Option<OrderUse> {
        let index = match self.plan {
            Some(p) if p.order == 0 && !always => {
                self.used |= USED_ORDER;
                return None;
            }
            Some(p) => p.order.max(1),
            None => {
                if !always && !self.rng.coin(40) {
                    return None;
                }
                1 + self.rng.range(ORDERS - 1)
            }
        };
        let n = 1 + self.rng.range(9);
        let seed = self.rng.range(100);
        let fill = |t: &str| {
            t.replace("{n}", &n.to_string())
                .replace("{s}", &seed.to_string())
        };
        let bare = STRATEGIES.len();
        let as_lex = !indexed && (self.plan.is_some() || !self.rng.coin(15));
        if as_lex {
            return Some(if index <= bare {
                OrderUse {
                    text: "lex".to_string(),
                    cut: Cut::None,
                    n: 0,
                    terse: None,
                }
            } else if index <= 2 * bare {
                OrderUse {
                    text: format!("lex/{n}"),
                    cut: Cut::Count,
                    n,
                    terse: None,
                }
            } else if KEYWORD_ORDERS[index - 1 - 2 * bare].1 == Cut::None {
                OrderUse {
                    text: "lex()".to_string(),
                    cut: Cut::None,
                    n: 0,
                    terse: Some("lex".to_string()),
                }
            } else {
                OrderUse {
                    text: format!("lex(count={n})"),
                    cut: Cut::Count,
                    n,
                    terse: Some(format!("lex/{n}")),
                }
            });
        }
        if self.plan.is_some_and(|p| p.order == index) {
            self.used |= USED_ORDER;
        }
        Some(if index <= bare {
            OrderUse {
                text: STRATEGIES[index - 1].to_string(),
                cut: Cut::None,
                n: 0,
                terse: None,
            }
        } else if index <= 2 * bare {
            let strategy = STRATEGIES[index - 1 - bare];
            OrderUse {
                text: format!("{strategy}/{n}"),
                cut: match strategy {
                    "extrema" => Cut::Strata,
                    "shells" => Cut::Depth,
                    _ => Cut::Count,
                },
                n,
                terse: None,
            }
        } else {
            let (text, cut, terse) = KEYWORD_ORDERS[index - 1 - 2 * bare];
            OrderUse {
                text: fill(text),
                cut,
                n,
                terse: terse.map(fill),
            }
        })
    }

    /// The clause, or the two clauses, of source kind `kind`. `like`
    /// gives the names to bind, for a unit that repeats an earlier
    /// one's names; fresh names are made otherwise.
    fn source_unit(&mut self, kind: usize, like: Option<&Unit>) -> Unit {
        let given = |i: usize| like.and_then(|u| u.elems.get(i)).map(|e| e.name.clone());
        let v = given(0).unwrap_or_else(|| self.name("k"));
        let mut continuous = false;
        let mut lead: Option<(String, Elem, usize)> = None;
        let (src, kind_of, size) = match kind {
            0 => {
                let lo = self.rng.range(5);
                let n = 1 + self.rng.range(6);
                (format!("{lo}..{}", lo + n), Kind::U64, n)
            }
            1 => {
                let n = 2 + self.rng.range(4);
                let list = (0..n)
                    .map(|i| (i * 10 + self.rng.range(10)).to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                (list, Kind::U64, n)
            }
            2 => {
                let n = 2 + self.rng.range(3);
                let list = (0..n)
                    .map(|_| self.rng.pick(WORDS).to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                (list, Kind::Str, n)
            }
            3 => {
                let n = 2 + self.rng.range(6);
                let extent = 100 * (1 + self.rng.range(1000));
                (format!("partitions(\"*/{n}\", {extent})"), Kind::Part, n)
            }
            4 => (
                format!(
                    "partitions('{}%,{}%,*')",
                    10 + self.rng.range(30),
                    10 + self.rng.range(30)
                ),
                Kind::Part,
                3,
            ),
            5 => {
                let lo = 1 + self.rng.range(3);
                let hi = 5 + self.rng.range(20);
                (format!("{lo}..{hi}"), Kind::U64, hi - lo)
            }
            6 => {
                let n = 2 + self.rng.range(3);
                let list = (0..n)
                    .map(|i| format!("{}.{}", i, self.rng.range(10)))
                    .collect::<Vec<_>>()
                    .join(",");
                (list, Kind::F64, n)
            }
            7 => {
                self.needs |= NEED_RANGE;
                ("{fzlo}..{fzhi}".to_string(), Kind::U64, 5)
            }
            8 => {
                self.needs |= NEED_RANGE;
                if self.rng.coin(50) {
                    ("0..12..{fzstep}".to_string(), Kind::U64, 6)
                } else {
                    ("{fzlo}..{fzhi}..{fzstep}".to_string(), Kind::U64, 3)
                }
            }
            9 => {
                let n = 2 + self.rng.range(3);
                let items: Vec<String> = (0..n)
                    .map(|i| {
                        if i % 2 == 0 {
                            (i + self.rng.range(3) * 10).to_string()
                        } else {
                            format!("{i}.5")
                        }
                    })
                    .collect();
                let list = if self.rng.coin(50) {
                    format!("[{}]", items.join(", "))
                } else {
                    items.join(",")
                };
                (list, Kind::F64, n)
            }
            10 => {
                self.needs |= NEED_REF;
                ("fzn".to_string(), Kind::U64, 1)
            }
            11 => {
                self.needs |= NEED_REF;
                ("{fzn}".to_string(), Kind::U64, 1)
            }
            12 | 13 => {
                let (wire, need, kind_of) = if kind == 12 {
                    ("fznums", NEED_NUMS, Kind::DynNum)
                } else {
                    ("fzwords", NEED_WORDS, Kind::DynWord)
                };
                self.needs |= need;
                let src = if self.rng.coin(50) {
                    wire.to_string()
                } else {
                    format!("{{{wire}}}")
                };
                (src, kind_of, 3)
            }
            14 => {
                self.needs |= NEED_LIMITS;
                // The unit's first name is the key, bound first; the
                // composed name reads it and binds the second.
                let limit = given(1).unwrap_or_else(|| self.name("k"));
                let src = format!("{{fzlimit_{{{v}}}}}");
                lead = Some((
                    "[\"a\", \"b\"]".to_string(),
                    Elem {
                        name: limit,
                        kind: Kind::DynNum,
                    },
                    2,
                ));
                (src, Kind::Str, 1)
            }
            15 => {
                self.needs |= NEED_ROWS;
                ("fzrows.partitions".to_string(), Kind::Part, 4)
            }
            16 => {
                self.needs |= NEED_ALL;
                ("fzall.partitions".to_string(), Kind::Part, 1)
            }
            17 => {
                self.needs |= NEED_COMPUTED;
                ("fzcomp.partitions".to_string(), Kind::Part, 3)
            }
            18 => {
                continuous = true;
                let lo = self.rng.range(3);
                (
                    format!("{lo}.0..{}.0", lo + 1 + self.rng.range(3)),
                    Kind::F64,
                    1,
                )
            }
            19 => {
                continuous = true;
                ("uniform01()".to_string(), Kind::F64, 1)
            }
            20 => {
                continuous = true;
                let src = self.rng.pick(&[
                    "normal(0, 1)",
                    "normal()",
                    "exponential(1)",
                    "exponential(1) on 0.0..1.0",
                    "normal(10, 2) on 8.0..12.0",
                ]);
                (src.to_string(), Kind::F64, 1)
            }
            22 => {
                let n = 2 + self.rng.range(3);
                let list = (0..n)
                    .map(|_| self.rng.pick(QUOTED).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                (format!("[{list}]"), Kind::Str, n)
            }
            // A bare name in a range is the reference its placeholder
            // is (comprehension_forms.md §3.1.4): the same ranges as 7
            // and 8, alone and in an expression.
            23 => {
                self.needs |= NEED_RANGE;
                let forms = [
                    ("fzlo..fzhi", 5),
                    ("0..12..fzstep", 6),
                    ("fzlo..fzhi step fzstep", 3),
                    ("fzlo..=(fzhi + 1)", 7),
                ];
                let (src, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), Kind::U64, size)
            }
            // Constants the build knows, read by name and by
            // placeholder, as a list and as a range's bound: the build
            // counts each, so every strategy orders a space of them.
            CONST_SOURCE => {
                self.needs |= NEED_CONSTS;
                let forms = [
                    ("fzcnums", Kind::DynNum, 3),
                    ("{fzcnums}", Kind::DynNum, 3),
                    ("0..fzcn", Kind::U64, 4),
                    ("1..={fzcn}", Kind::U64, 4),
                    ("0..(fzcn + 1)", Kind::U64, 5),
                ];
                let (src, kind_of, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), kind_of, size)
            }
            // A list a literal makes per cycle (polydat_grammar.md
            // §2.5), read by name, by placeholder, and written in place.
            26 => {
                self.needs |= NEED_LISTS;
                let forms = [
                    ("fzlist", 3),
                    ("{fzlist}", 3),
                    ("[fzvals[1], vec_len(fzvals), 4]", 3),
                ];
                let (src, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), Kind::U64, size)
            }
            // A slice and a tail of a list wire (polydat_grammar.md
            // §6.4): a slice's end past the list is the end.
            27 => {
                self.needs |= NEED_LISTS;
                let forms = [
                    ("fzvals[1..3]", 2),
                    ("fzvals[4..]", 2),
                    ("fzvals[..=1]", 2),
                    ("fzvals[2..99]", 4),
                    ("vec_tail(fzvals, 3)", 3),
                ];
                let (src, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), Kind::U64, size)
            }
            // A record member's list, whole and sliced.
            28 => {
                self.needs |= NEED_LISTS;
                let forms = [("fzrec.xs", 3), ("fzrec.xs[1..]", 2)];
                let (src, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), Kind::U64, size)
            }
            // A placeholder that is a whole operand of an expression
            // beside a bare name, and a slice whose bounds are bare
            // names (comprehension_forms.md §3.1.5): each name is read
            // as it is alone, so the source yields what its bare form
            // yields. `fzvals` holds six values, `fzn` 4, `fzlo` 2 and
            // `fzhi` 7, past the end.
            29 => {
                self.needs |= NEED_LISTS | NEED_REF | NEED_RANGE;
                let forms = [
                    ("vec_tail(fzvals, {fzn})", 4),
                    ("fzvals[{fzlo}..{fzhi}]", 4),
                    ("fzvals[fzlo..fzhi]", 4),
                    ("vec_tail(fzvals[{fzlo}..], {fzn} - 1)", 3),
                ];
                let (src, size) = forms[self.rng.range(forms.len())];
                (src.to_string(), Kind::U64, size)
            }
            _ => {
                let bound = given(1).unwrap_or_else(|| self.name("k"));
                let hi = 2 + self.rng.range(3);
                let src = if kind == 24 {
                    format!("0..(1 + {v})")
                } else {
                    format!("0..(1 + {{{v}}})")
                };
                lead = Some((
                    format!("1..{hi}"),
                    Elem {
                        name: bound,
                        kind: Kind::U64,
                    },
                    hi,
                ));
                (src, Kind::U64, hi)
            }
        };
        match lead {
            // The lead clause binds the unit's first name, which the
            // second clause's source reads; the second clause binds
            // the name carried in `lead`.
            Some((lead_src, second, lead_size)) => {
                let first = Elem {
                    name: v.clone(),
                    kind: kind_of,
                };
                Unit {
                    text: format!("{v} in {lead_src}, {} in {src}", second.name),
                    elems: vec![first, second],
                    size: lead_size * size,
                    continuous,
                    source: kind,
                    zip: None,
                    lists: false,
                }
            }
            None => Unit {
                text: format!("{v} in {src}"),
                elems: vec![Elem {
                    name: v,
                    kind: kind_of,
                }],
                size,
                continuous,
                source: kind,
                zip: None,
                lists: false,
            },
        }
    }

    /// One unit of a comprehension: a zip group or a clause of a
    /// source kind, by the plan or by draw. `like` makes a unit of the
    /// same shape that binds the same names.
    fn unit(&mut self, like: Option<&Unit>) -> Unit {
        let zip = match (like, self.plan) {
            (Some(u), _) => u.zip,
            (None, Some(p)) => (1..=3).contains(&p.clause).then(|| p.clause - 1),
            (None, None) => {
                if self.rng.coin(15) {
                    Some(self.rng.range(3))
                } else {
                    None
                }
            }
        };
        let Some(form) = zip else {
            let kind = match (like, self.plan) {
                (Some(u), _) => u.source,
                (None, Some(p)) => p.source,
                (None, None) => self.rng.range(SOURCES.len()),
            };
            return self.source_unit(kind, like);
        };
        // Parallel-iter (zip) group.
        let vars: Vec<String> = match like {
            Some(u) => u.elems.iter().map(|e| e.name.clone()).collect(),
            None => {
                let k = 2 + self.rng.range(2);
                (0..k).map(|_| self.name("z")).collect()
            }
        };
        let size = 2 + self.rng.range(4);
        // Over a list source, the group zips list wires, a slice of one,
        // a tail of one and a list literal beside ranges, each of
        // `size` elements, whose counts the build does not know but the
        // traversal counts when it opens (comprehension_forms.md §3.3).
        let planned = match (like, self.plan) {
            (Some(u), _) => u.lists,
            (None, Some(p)) => LIST_SOURCES.contains(&p.source),
            (None, None) => self.rng.coin(30),
        };
        if planned {
            self.needs |= NEED_LISTS;
        }
        let literal = (1..=size)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let srcs: Vec<String> = vars
            .iter()
            .enumerate()
            .map(|(i, _)| match (planned, i % 4) {
                (false, _) | (true, 3) => format!("0..{size}"),
                (true, 0) => format!("fzvals[0..{size}]"),
                (true, 1) => format!("vec_tail(fzvals, {size})"),
                _ => format!("[{literal}]"),
            })
            .collect();
        let rhs = match form {
            0 => format!("({})", srcs.join(", ")),
            1 => format!("zip_truncate({})", srcs.join(", ")),
            _ => format!("zip_cycle({})", srcs.join(", ")),
        };
        Unit {
            text: format!("({}) in {rhs}", vars.join(", ")),
            elems: vars
                .into_iter()
                .map(|name| Elem {
                    name,
                    kind: Kind::U64,
                })
                .collect(),
            size,
            continuous: false,
            source: 0,
            zip,
            lists: planned,
        }
    }

    /// `<operand> <cmp> <literal>` over one of `elems`: a number
    /// against a number, a word against a word. A partition is no
    /// scalar, so a space of partitions alone compares a wire of the
    /// enclosing scope, which a `for` predicate may read.
    fn comparison(&mut self, elems: &[Elem]) -> String {
        let scalars: Vec<&Elem> = elems.iter().filter(|e| e.kind != Kind::Part).collect();
        let cmp = self.cmp();
        if scalars.is_empty() {
            self.needs |= NEED_CAP;
            return format!("{{fzcap}} {cmp} {}", self.rng.range(50));
        }
        let e = scalars[self.rng.range(scalars.len())];
        match e.kind {
            Kind::Str | Kind::DynWord => {
                if self.rng.coin(50) {
                    format!("{{{}}} {cmp} {}", e.name, self.rng.pick(QUOTED))
                } else {
                    format!("{{{}}} {cmp} \"{}\"", e.name, self.rng.pick(WORDS))
                }
            }
            _ => format!("{{{}}} {cmp} {}", e.name, self.rng.range(50)),
        }
    }

    /// `{name} <cmp> {fzcap}` over a numeric one of `elems`, the right
    /// side a wire of the enclosing scope; a comparison of that wire
    /// alone where no element is numeric.
    fn outer_comparison(&mut self, elems: &[Elem]) -> String {
        self.needs |= NEED_CAP;
        let numeric: Vec<&Elem> = elems
            .iter()
            .filter(|e| matches!(e.kind, Kind::U64 | Kind::F64 | Kind::DynNum))
            .collect();
        let cmp = self.cmp();
        if numeric.is_empty() {
            format!("{{fzcap}} {cmp} {}", self.rng.range(50))
        } else {
            let e = numeric[self.rng.range(numeric.len())];
            format!("{{{}}} {cmp} {{fzcap}}", e.name)
        }
    }

    /// A comparison against the member `n` of the record `fzrec` of the
    /// enclosing scope (3), read through the placeholder of its path,
    /// `{fzrec.n}`, inside a call too, and conjoined with the same
    /// comparison written with the member's wire, `{fzrec__n}`, which
    /// it reads (comprehension_forms.md §3.1.5): the two halves agree
    /// on every tuple, so the predicate keeps what either alone keeps.
    fn member_comparison(&mut self, elems: &[Elem]) -> String {
        self.needs |= NEED_LISTS;
        let numeric: Vec<&Elem> = elems
            .iter()
            .filter(|e| matches!(e.kind, Kind::U64 | Kind::F64 | Kind::DynNum))
            .collect();
        let cmp = self.cmp();
        let path = if self.rng.coin(50) {
            "{fzrec.n}"
        } else {
            "to_f64({fzrec.n})"
        };
        match numeric.first() {
            None => format!("{path} {cmp} 2 && {{fzrec__n}} {cmp} 2"),
            Some(_) => {
                let e = numeric[self.rng.range(numeric.len())];
                format!("{{{0}}} {cmp} {path} && {{{0}}} {cmp} {{fzrec__n}}", e.name)
            }
        }
    }

    /// `{name}` or `!{name}` over one of `elems`, of any kind, or over
    /// the wire `fzcap` of the enclosing scope where there is none: a
    /// value read for its truth alone.
    fn bare_operand(&mut self, elems: &[Elem]) -> String {
        let name = if elems.is_empty() {
            self.needs |= NEED_CAP;
            "fzcap".to_string()
        } else {
            elems[self.rng.range(elems.len())].name.clone()
        };
        if self.rng.coin(50) {
            format!("!{{{name}}}")
        } else {
            format!("{{{name}}}")
        }
    }

    /// The predicate of shape `shape` (an index into [`PREDICATES`],
    /// not 0) over `elems`.
    fn predicate(&mut self, shape: usize, elems: &[Elem]) -> String {
        if shape == 4 {
            return self.outer_comparison(elems);
        }
        if shape == 5 {
            return self.bare_operand(elems);
        }
        if shape == 6 {
            return self.member_comparison(elems);
        }
        let first = self.comparison(elems);
        match shape {
            2 | 3 => {
                let join = if shape == 2 { "&&" } else { "||" };
                let second = self.comparison(elems);
                format!("{first} {join} {second}")
            }
            _ => first,
        }
    }

    /// The trailing modifiers of a comprehension over `elems`, chained
    /// as the plan's chain says. `force_where` asks for a `where` even
    /// where the plan says none, `orders` is false for a space whose
    /// members are already ordered, and `indexed` says whether the
    /// space has an index function ([`Gen::order_use`]).
    fn modifiers(
        &mut self,
        elems: &[Elem],
        force_where: bool,
        orders: bool,
        indexed: bool,
    ) -> Vec<Mod> {
        let chain = match self.plan {
            Some(p) => p.chain,
            None => {
                if self.rng.coin(25) {
                    1 + self.rng.range(CHAINS.len() - 1)
                } else {
                    0
                }
            }
        };
        let shape = match self.plan {
            Some(p) => p.predicate,
            None => {
                if !self.rng.coin(40) {
                    0
                } else if !self.rng.coin(40) {
                    1
                } else {
                    2 + self.rng.range(PREDICATES.len() - 2)
                }
            }
        };
        // The first `where`: the planned shape, or one comparison when
        // the chain or the caller requires a `where` the plan lacks.
        let lead_where = |g: &mut Gen, required: bool| -> Option<Mod> {
            match shape {
                0 if required => Some(Mod::Where(g.comparison(elems))),
                0 => None,
                s => Some(Mod::Where(g.predicate(s, elems))),
            }
        };
        let order = |g: &mut Gen, required: bool| -> Option<Mod> {
            if orders {
                g.order_use(required, indexed).map(Mod::Order)
            } else {
                None
            }
        };
        let mut mods = Vec::new();
        match chain {
            1 => {
                mods.extend(lead_where(self, true));
                mods.push(Mod::Where(self.comparison(elems)));
                mods.extend(order(self, false));
            }
            2 => {
                mods.extend(lead_where(self, force_where));
                mods.extend(order(self, true));
                mods.push(Mod::Where(self.comparison(elems)));
            }
            3 => {
                mods.extend(lead_where(self, force_where));
                mods.extend(order(self, true));
                mods.extend(order(self, true));
            }
            4 => {
                mods.extend(lead_where(self, true));
                mods.extend(order(self, true));
                mods.push(Mod::Where(self.comparison(elems)));
                mods.extend(order(self, true));
            }
            _ => {
                mods.extend(lead_where(self, force_where));
                mods.extend(order(self, false));
            }
        }
        mods
    }

    /// A comprehension. `force_where` gives it a `where` even where
    /// the plan says none, for a base a derivation adds a `where` to.
    fn comprehension(&mut self, force_where: bool) -> Comp {
        let shape = match self.plan {
            Some(p) => p.clause,
            None => match self.rng.range(100) {
                0..8 => REPEATED,
                8..16 => UNION,
                _ => 0,
            },
        };
        let mut units = Vec::new();
        let mut size = 1usize;
        for _ in 0..1 + self.rng.range(3) {
            let unit = self.unit(None);
            size = size.saturating_mul(unit.size.max(1));
            units.push(unit);
            if size > MAX_TUPLES {
                break;
            }
        }
        let elems: Vec<Elem> = units.iter().flat_map(|u| u.elems.clone()).collect();
        let continuous = units.iter().any(|u| u.continuous);
        // A cartesian has an index function when each clause has one:
        // a literal range or list, or an interval. A zip group has one
        // alone and not beside another clause.
        let mut indexed = units.iter().all(|u| match u.zip {
            Some(_) => units.len() == 1 && !u.lists,
            None => INDEXED.contains(&u.source),
        });
        let spaced = self.trivia(20);
        let comma = if spaced { " , " } else { ", " };
        let join = |units: &[Unit]| -> String {
            units
                .iter()
                .map(|u| u.text.clone())
                .collect::<Vec<_>>()
                .join(comma)
        };
        // The same names over fresh sources: the next sub-space.
        let again = |g: &mut Gen| -> Vec<Unit> { units.iter().map(|u| g.unit(Some(u))).collect() };
        let (clauses, orders) = match shape {
            REPEATED => {
                let second = again(self);
                (format!("{}{comma}{}", join(&units), join(&second)), true)
            }
            UNION => {
                let mut members = vec![units.clone(), again(self)];
                if self.rng.coin(30) {
                    members.push(again(self));
                }
                let mut filtered = false;
                let members: Vec<String> = members
                    .iter()
                    .map(|m| {
                        // A continuous member is sampled before it is
                        // united; a discrete one may be filtered.
                        let own = if continuous {
                            self.order_use(false, indexed).map(Mod::Order)
                        } else if self.rng.coin(30) {
                            // A filtered member has no index function.
                            filtered = true;
                            Some(Mod::Where(self.comparison(&elems)))
                        } else {
                            None
                        };
                        format!("for {}{}", join(m), mods_text(own.as_slice()))
                    })
                    .collect();
                indexed &= !filtered;
                let close = if spaced { ", ]" } else { " ]" };
                (format!("[ {}{close}", members.join(", ")), !continuous)
            }
            _ => (join(&units), true),
        };
        let mods = self.modifiers(&elems, force_where, orders, indexed);
        Comp {
            clauses,
            mods,
            elems,
            continuous,
            indexed,
        }
    }

    /// An expression of a whole number over the scope's elements, or
    /// `cycle`: an element a numeric node reads as it is, or a
    /// partition's start.
    fn number(&mut self, elems: &[Elem]) -> String {
        let usable: Vec<String> = elems
            .iter()
            .filter_map(|e| match e.kind {
                Kind::U64 | Kind::DynNum => Some(e.name.clone()),
                Kind::Part => Some(format!("start_of({})", e.name)),
                Kind::F64 | Kind::Str | Kind::DynWord => None,
            })
            .collect();
        if usable.is_empty() || self.rng.coin(30) {
            "cycle".into()
        } else {
            usable[self.rng.range(usable.len())].clone()
        }
    }

    /// Any element's name, or `cycle`, for a string to hold.
    fn any(&mut self, elems: &[Elem]) -> String {
        if elems.is_empty() || self.rng.coin(30) {
            "cycle".into()
        } else {
            elems[self.rng.range(elems.len())].name.clone()
        }
    }

    /// A random body statement that references the scope's elements.
    /// `depth` bounds nesting of further `for` blocks.
    fn body_statement(&mut self, elems: &[Elem], depth: usize, out: &mut Vec<Expected>) -> String {
        let kind = self.rng.range(12);
        self.body_statement_kind(kind, elems, depth, out)
    }

    /// The body statement of arm `kind`: 0 and 1 hash, 2 string, 3
    /// extern, 4 const, 5 cursor, 6 producer binding, 7 a nested
    /// traversal while `depth` allows, and `mod` otherwise.
    fn body_statement_kind(
        &mut self,
        kind: usize,
        elems: &[Elem],
        depth: usize,
        out: &mut Vec<Expected>,
    ) -> String {
        match kind {
            0 | 1 => {
                let n = self.name("v");
                let a = self.number(elems);
                format!("{n} := hash({a})")
            }
            2 => {
                let n = self.name("s");
                let a = self.any(elems);
                let b = self.any(elems);
                format!("{n} := \"{{{a}}}-{{{b}}}\"")
            }
            3 => {
                let n = self.name("e");
                format!("extern {n} : u64 = {}", self.rng.range(1000))
            }
            4 => {
                let n = self.name("c");
                format!("const {n} := {}", self.rng.range(1000))
            }
            5 => {
                // Over a partition element where the scope has one,
                // which is the form a partitioned body is written in,
                // and over its full extent otherwise. The random
                // generator also writes the `over` of a wire that is
                // no partition, which the compiler refuses.
                let parts: Vec<&Elem> = elems.iter().filter(|e| e.kind == Kind::Part).collect();
                let over = if !parts.is_empty() {
                    format!(" over {}", parts[self.rng.range(parts.len())].name)
                } else if self.plan.is_none() && self.rng.coin(15) {
                    format!(" over {}", self.any(elems))
                } else {
                    String::new()
                };
                let n = self.name("rows");
                format!(
                    "cursor {n} = range(0, {}){over}",
                    100 + self.rng.range(1000)
                )
            }
            6 => {
                // Producer binding inside a body.
                let c = self.comprehension(false);
                let n = self.name("prod");
                out.push(Expected::Producer { names: c.names() });
                let line = format!("{n} := for {}", c.text());
                self.producers.push((n, c));
                line
            }
            7 if depth > 0 => self.traversal(depth - 1, out),
            9 => {
                // A fold in the body over a `for` expression of its own,
                // starting from an element of the body's tuple.
                let n = self.name("fold");
                let a = self.number(elems);
                format!(
                    "{n} := fold(for fzi in 0..{}, u64_add(_, _), mod({a}, 97))",
                    1 + self.rng.range(5)
                )
            }
            10 => {
                // A stdlib reducer: its `source` is a `for` parameter and
                // its map a function with a hole.
                let n = self.name("red");
                let a = self.number(elems);
                let reducer = ["sum_of", "mean_of", "count_of", "max_of"][self.rng.range(4)];
                format!(
                    "{n} := {reducer}(for fzi in 1..{}, map: to_f64(_)) + to_f64(mod({a}, 5))",
                    2 + self.rng.range(4)
                )
            }
            11 => {
                // The enclosing scope's stream, read as the list it
                // keeps (carried_folds.md §5.4).
                let n = self.name("kept");
                let a = self.number(elems);
                format!("{n} := vec_len(fz_st) + mod({a}, 7) + vec_sum(fz_st)")
            }
            _ => {
                let n = self.name("w");
                let a = self.number(elems);
                format!("{n} := mod({a}, {})", 1 + self.rng.range(100))
            }
        }
    }

    /// A `for` traversal statement with a random body.
    fn traversal(&mut self, depth: usize, out: &mut Vec<Expected>) -> String {
        let use_producer = !self.producers.is_empty() && self.rng.coin(30);
        let (head, elems) = if use_producer {
            let (producer, base) = self.producers[self.rng.range(self.producers.len())].clone();
            out.push(Expected::TraversalOverProducer {
                producer: producer.clone(),
            });
            if self.rng.coin(40) {
                // A derived head: `for base where ... order ... {`.
                let which = match self.plan {
                    Some(p) => derive_which(p.derive),
                    None => self.rng.range(5),
                };
                let (text, _) = self.derivation(&producer, &base, which);
                (text, base.elems)
            } else {
                (producer, base.elems)
            }
        } else {
            let c = self.comprehension(false);
            out.push(Expected::Traversal { names: c.names() });
            (c.text(), c.elems)
        };
        self.traversal_body(head, &elems, depth, out)
    }

    /// A traversal over the comprehension, producer, or derived head
    /// `head` with elements `elems`. A planned body holds the plan's
    /// body statement, then a nested traversal while `depth` allows,
    /// so the planned depth is always reached, then up to two random
    /// statements, then a string that reads every element, then the
    /// count of each cursor projection the program's sources traverse,
    /// read as a wire; the innermost planned body also takes the
    /// statement to refuse, when the generator holds one.
    fn traversal_body(
        &mut self,
        head: String,
        elems: &[Elem],
        depth: usize,
        out: &mut Vec<Expected>,
    ) -> String {
        // A body sees the producers bound in it. The random generator
        // also lets a nested traversal name one of an enclosing scope,
        // which the compiler refuses by name.
        let outer = match self.plan {
            Some(_) => std::mem::take(&mut self.producers),
            None => Vec::new(),
        };
        let saved = self.producers.len();
        let mut body = Vec::new();
        match self.plan {
            Some(p) => {
                if depth == 0
                    && let Some(refused) = self.inject.take()
                {
                    body.extend(refused.lines().map(str::to_string));
                }
                body.push(self.body_statement_kind(BODY_KINDS[p.body], elems, depth, out));
                if depth > 0 {
                    body.push(self.traversal(depth - 1, out));
                }
                for _ in 0..self.rng.range(3) {
                    body.push(self.body_statement(elems, depth, out));
                }
                let holes: Vec<String> = elems.iter().map(|e| format!("{{{}}}", e.name)).collect();
                let n = self.name("tup");
                body.push(format!("{n} := \"{}\"", holes.join("|")));
                // A program whose sources traverse a cursor's
                // projection also reads it as a wire, in an expression
                // of the body.
                for (bit, cursor) in [
                    (NEED_ROWS, "fzrows"),
                    (NEED_ALL, "fzall"),
                    (NEED_COMPUTED, "fzcomp"),
                ] {
                    if self.needs & bit != 0 {
                        let n = self.name("parts");
                        body.push(format!("{n} := partition_count({cursor}.partitions)"));
                    }
                }
            }
            None => {
                let n = 1 + self.rng.range(4);
                for _ in 0..n {
                    body.push(self.body_statement(elems, depth, out));
                }
            }
        }
        self.producers.truncate(saved);
        if self.plan.is_some() {
            self.producers = outer;
        }
        let comment = if self.trivia(25) { " // traverse" } else { "" };
        let brace = if self.trivia(20) { "{" } else { " {" };
        format!(
            "for {head}{brace}{comment}\n{}\n}}",
            body.iter()
                .map(|s| format!("    {s}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    }

    /// A derivation of the producer `base_name`, whose comprehension is
    /// `base`: `base where <pred>` (`which` 0), `base order <spec>`
    /// (1), both (2), `base where <pred> where <pred>` (3), or `base
    /// order <spec> where <pred>` (4) ([`derive_which`]). A base with no
    /// elements takes an order in place of its `where`s. Returns its
    /// text and the comprehension it denotes, the base's clauses under
    /// the base's modifiers and then its own.
    fn derivation(&mut self, base_name: &str, base: &Comp, which: usize) -> (String, Comp) {
        self.used |= USED_DERIVE;
        let kinds: &[char] = match which {
            0 => &['w'],
            1 => &['o'],
            3 => &['w', 'w'],
            4 => &['o', 'w'],
            _ => &['w', 'o'],
        };
        let mut own = Vec::new();
        for kind in kinds {
            if *kind == 'w' {
                if !base.elems.is_empty() {
                    own.push(Mod::Where(self.comparison(&base.elems)));
                }
            } else if let Some(order) = self.order_use(true, base.indexed) {
                own.push(Mod::Order(order));
            }
        }
        if own.is_empty()
            && let Some(order) = self.order_use(true, base.indexed)
        {
            own.push(Mod::Order(order));
        }
        let text = format!("{base_name}{}", mods_text(&own));
        let mut mods = base.mods.clone();
        mods.extend(own);
        (
            text,
            Comp {
                mods,
                ..base.clone()
            },
        )
    }

    /// The derivation shape: the plan's, or a draw.
    fn derive_shape(&mut self) -> usize {
        match self.plan {
            Some(p) => p.derive,
            None => self.rng.range(DERIVES.len()),
        }
    }

    /// Bind `name := for <text>` as a producer whose names resolve at
    /// compile time, so the parsed form reports none.
    fn bind_derived(
        &mut self,
        lines: &mut Vec<String>,
        out: &mut Vec<Expected>,
        text: String,
        comp: Comp,
    ) -> String {
        let name = self.name("derived");
        out.push(Expected::Producer { names: Vec::new() });
        lines.push(format!("{name} := for {text}"));
        self.producers.push((name.clone(), comp));
        name
    }

    /// A top-level producer binding, and a derived producer over it
    /// when `derived` says so (the plan's choice, or a coin): one
    /// derivation, or a derivation of a derivation.
    fn top_producer(
        &mut self,
        lines: &mut Vec<String>,
        out: &mut Vec<Expected>,
        derived: Option<bool>,
    ) -> (String, Comp) {
        let shape = self.derive_shape();
        let c = self.comprehension(shape >= DERIVE_OVER_WHERE);
        let name = self.name("sweep");
        out.push(Expected::Producer { names: c.names() });
        self.producers.push((name.clone(), c.clone()));
        let comment = if self.trivia(25) { "   # sweep" } else { "" };
        lines.push(format!("{name} := for {}{comment}", c.text()));
        if derived.unwrap_or_else(|| self.rng.coin(50)) {
            if shape == DERIVE_CHAIN {
                let (text, first) = self.derivation(&name, &c, 0);
                let mid = self.bind_derived(lines, out, text, first.clone());
                let (text, second) = self.derivation(&mid, &first, 2);
                self.bind_derived(lines, out, text, second);
            } else {
                let (text, comp) = self.derivation(&name, &c, derive_which(shape));
                self.bind_derived(lines, out, text, comp);
            }
        }
        (name, c)
    }

    /// The declarations the program's sources read, in [`DECLS`] order.
    fn declarations(&self) -> Vec<String> {
        DECLS
            .iter()
            .filter(|(bit, _)| self.needs & bit != 0)
            .map(|(_, text)| text.to_string())
            .collect()
    }

    /// The program of a plan: the planned form, whose traversal nests
    /// `depth` deep, then an optional plain binding.
    fn planned_program(&mut self, p: ForPlan) -> (String, Vec<Expected>) {
        let mut out = Vec::new();
        let mut lines = Vec::new();
        if self.rng.coin(50) {
            lines.push(format!("extern seed: u64 = {}", self.rng.range(100)));
        }
        // The header of the planned traversal: the statements it
        // needs before it, its text as two parts, and what it denotes.
        let bound;
        let (prefix, own, flat) = match p.form {
            0..=2 => {
                if p.form < 2 {
                    self.top_producer(&mut lines, &mut out, Some(p.form == 1));
                }
                bound = lines.clone();
                let c = self.comprehension(false);
                out.push(Expected::Traversal { names: c.names() });
                (c.clauses.clone(), c.mods.clone(), c)
            }
            _ => {
                let (mut name, mut base) = self.top_producer(&mut lines, &mut out, Some(false));
                if p.form == 4 && p.derive == DERIVE_CHAIN {
                    let (text, first) = self.derivation(&name, &base, 0);
                    name = self.bind_derived(&mut lines, &mut out, text, first.clone());
                    base = first;
                }
                bound = lines.clone();
                out.push(Expected::TraversalOverProducer {
                    producer: name.clone(),
                });
                if p.form == 4 {
                    let which = if p.derive == DERIVE_CHAIN {
                        2
                    } else {
                        derive_which(p.derive)
                    };
                    let (text, flat) = self.derivation(&name, &base, which);
                    let own = flat.mods[base.mods.len()..].to_vec();
                    debug_assert_eq!(text, format!("{name}{}", mods_text(&own)));
                    (name, own, flat)
                } else {
                    (name, Vec::new(), base)
                }
            }
        };
        let head = format!("{prefix}{}", mods_text(&own));
        let stmt = self.traversal_body(head, &flat.elems, p.depth, &mut out);
        lines.push(stmt);
        if self.rng.coin(30) {
            let plain = self.name("plain");
            lines.push(format!("{plain} := hash(cycle)"));
        }
        let mut top = vec![
            "input cycle: u64".to_string(),
            "extern fz_st: stream(u64, keep: 4)".to_string(),
        ];
        top.extend(self.declarations());
        self.probed = Some(Probed {
            top: top.clone(),
            bound,
            prefix,
            own,
            flat,
        });
        top.extend(lines);
        (top.join("\n") + "\n", out)
    }

    /// A whole program: an input, a few top-level statements, one to
    /// three `for` forms. A planned generator makes the plan's program.
    fn program(&mut self) -> (String, Vec<Expected>) {
        if let Some(p) = self.plan {
            return self.planned_program(p);
        }
        let mut out = Vec::new();
        let mut lines = Vec::new();
        if self.rng.coin(50) {
            lines.push(format!("extern seed: u64 = {}", self.rng.range(100)));
        }
        let n = 1 + self.rng.range(3);
        for _ in 0..n {
            match self.rng.range(3) {
                0 => {
                    self.top_producer(&mut lines, &mut out, None);
                }
                _ => {
                    let depth = self.rng.range(3);
                    let stmt = self.traversal(depth, &mut out);
                    lines.push(stmt);
                }
            }
            if self.rng.coin(30) {
                let plain = self.name("plain");
                lines.push(format!("{plain} := hash(cycle)"));
            }
        }
        let mut top = vec![
            "input cycle: u64".to_string(),
            "extern fz_st: stream(u64, keep: 4)".to_string(),
        ];
        top.extend(self.declarations());
        top.extend(lines);
        (top.join("\n") + "\n", out)
    }
}

/// The header of a plan's top traversal as the generator made it.
struct Probed {
    /// The input and the declarations the program's sources read.
    top: Vec<String>,
    /// The statements before the traversal: the producers it reads.
    bound: Vec<String>,
    /// The header before its own modifiers: a comprehension's clauses,
    /// or a producer's name.
    prefix: String,
    /// The header's own modifiers.
    own: Vec<Mod>,
    /// What the header denotes: the clauses, under every modifier of
    /// the producer chain and then the header's own.
    flat: Comp,
}

/// The programs that list a planned traversal's tuples, and what the
/// lists must satisfy.
struct Probe {
    /// The same clauses under every `where` of the header and none of
    /// its orders, over a one-line body, for a discrete space.
    reference: Option<String>,
    /// The header with its last order, a keyword form, written in the
    /// `/n` form that dispenses the same tuples.
    terse: Option<String>,
    /// Whether no order of the header truncates, so the header
    /// dispenses a permutation of the reference.
    uncut: bool,
    /// The count the header dispenses of a larger space: its one
    /// order's, when that order is the last modifier and truncates by
    /// a count of tuples. A continuous space has no reference, and
    /// the count is then the exact length.
    count: Option<usize>,
}

impl Probed {
    fn probe(&self) -> Probe {
        const BODY: &str = " {\n    fzprobe := hash(cycle)\n}\n";
        let program = |head: &str, bound: &[String]| -> String {
            let mut lines = self.top.clone();
            lines.extend(bound.iter().cloned());
            format!("{}\nfor {head}{BODY}", lines.join("\n"))
        };
        let wheres: Vec<&String> = self
            .flat
            .mods
            .iter()
            .filter_map(|m| match m {
                Mod::Where(p) => Some(p),
                Mod::Order(_) => None,
            })
            .collect();
        let orders: Vec<&OrderUse> = self
            .flat
            .mods
            .iter()
            .filter_map(|m| match m {
                Mod::Order(o) => Some(o),
                Mod::Where(_) => None,
            })
            .collect();
        let reference = (!self.flat.continuous).then(|| {
            let all: Vec<String> = wheres.iter().map(|p| format!("({p})")).collect();
            let filter = if all.is_empty() {
                String::new()
            } else {
                format!(" where {}", all.join(" && "))
            };
            program(&format!("{}{filter}", self.flat.clauses), &[])
        });
        let terse = match self.own.last() {
            Some(Mod::Order(OrderUse {
                terse: Some(terse), ..
            })) => {
                let mut own = self.own.clone();
                let last = own.len() - 1;
                own[last] = Mod::Order(OrderUse {
                    text: terse.clone(),
                    cut: Cut::None,
                    n: 0,
                    terse: None,
                });
                Some(program(
                    &format!("{}{}", self.prefix, mods_text(&own)),
                    &self.bound,
                ))
            }
            _ => None,
        };
        let count = match (orders.as_slice(), self.flat.mods.last()) {
            ([only], Some(Mod::Order(_))) if matches!(only.cut, Cut::Count | Cut::Depth) => {
                // A continuous space is sampled to the count whatever
                // is filtered before; a `where` over samples is not
                // counted here.
                (!self.flat.continuous || wheres.is_empty()).then_some(only.n)
            }
            _ => None,
        };
        Probe {
            reference,
            terse,
            uncut: orders.iter().all(|o| o.cut == Cut::None),
            count,
        }
    }
}

/// What the generator emitted, in document order, for checking the
/// parsed AST against.
#[derive(Debug)]
enum Expected {
    Producer { names: Vec<String> },
    Traversal { names: Vec<String> },
    TraversalOverProducer { producer: String },
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

fn parse(src: &str) -> Result<PolydatFile, String> {
    let tokens = polydat::dsl::lexer::lex(src)?;
    polydat::dsl::parser::parse(tokens)
}

/// Collect every `for` form in document order.
fn collect_for_forms(stmts: &[Statement], out: &mut Vec<Expected>) {
    for s in stmts {
        match s {
            Statement::Binding(b) => {
                if let Expr::For(src) = &b.value {
                    out.push(Expected::Producer {
                        names: src.element_names(),
                    });
                }
            }
            Statement::For(f) => {
                match &f.source.kind {
                    ForSourceKind::Producer(p) => out.push(Expected::TraversalOverProducer {
                        producer: p.clone(),
                    }),
                    ForSourceKind::Derived { base, .. } => {
                        out.push(Expected::TraversalOverProducer {
                            producer: base.clone(),
                        })
                    }
                    ForSourceKind::Comprehension(_) => out.push(Expected::Traversal {
                        names: f.source.element_names(),
                    }),
                }
                collect_for_forms(&f.body, out);
            }
            _ => {}
        }
    }
}

fn same(a: &Expected, b: &Expected) -> bool {
    match (a, b) {
        (Expected::Producer { names: x }, Expected::Producer { names: y }) => x == y,
        (Expected::Traversal { names: x }, Expected::Traversal { names: y }) => x == y,
        (
            Expected::TraversalOverProducer { producer: x },
            Expected::TraversalOverProducer { producer: y },
        ) => x == y,
        _ => false,
    }
}

fn panic_text(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "<non-string panic>".into())
}

/// Count traversals and producers reachable from a program, recursing
/// into child programs.
fn count_lowered(p: &polydat::kernel::PolydatProgram, n: &mut usize) {
    *n += p.producers().len();
    for t in p.traversals() {
        *n += 1;
        count_lowered(&t.program, n);
    }
}

fn cryptic(msg: &str) -> bool {
    let m = msg.to_lowercase();
    msg.trim().is_empty()
        || m.contains("panic")
        || m.contains("index out of bounds")
        || m.contains("unreachable")
}

fn run_wellformed_pass(seed: u64, iterations: usize) -> Vec<String> {
    const MAX: usize = 8;
    let mut failures = Vec::new();
    // Invariant 6 is sampled — a sweep compiles the program once more
    // per tier, two of them through Cranelift, and a `for` body is a
    // child program compiled in its own right on top of that.
    // `FUZZ_ENGINE_SWEEP` is the stride; 0 turns it off, 1 sweeps every
    // program.
    let stride = env_u64("FUZZ_ENGINE_SWEEP", 8) as usize;
    let mut rng = Rng::new(seed);
    for i in 0..iterations {
        if failures.len() >= MAX {
            failures.push(format!("[seed {seed:#x}] … stopping after {MAX} failures"));
            break;
        }
        let mut g = Gen::new(rng.next_u64());
        let (source, expected) = g.program();
        let tag = format!("[seed {seed:#x}] iteration {i}: ");
        let repro = format!(
            "reproduce: FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test -p polydat --test suite fuzz_for_syntax::wellformed",
            i + 1
        );
        let sweep = stride != 0 && i % stride == 0;
        failures.extend(check_wellformed(&source, &expected, sweep, &tag, &repro).failures);
    }
    failures
}

/// What [`check_wellformed`] found.
struct Checked {
    failures: Vec<String>,
    /// Whether the program compiled and its traversals ran, so that it
    /// exercised its forms and did not end at an error.
    ran: bool,
    /// The sentence the program ended at, when it did not run.
    ended: Option<String>,
    /// The further checks made, by the names the superfuzz reports.
    checks: Vec<&'static str>,
    /// The dimensions of [`for_dimensions`], by index, whose value
    /// the program held no construct for.
    idle: Vec<usize>,
}

/// Invariants 1 to 6 over one well-formed program and the `for` forms
/// the generator emitted for it. `sweep` runs invariant 6, the
/// engine sweep. Each failure starts with `tag` and ends with `repro`.
fn check_wellformed(
    source: &str,
    expected: &[Expected],
    sweep: bool,
    tag: &str,
    repro: &str,
) -> Checked {
    let mut failures = Vec::new();
    let stopped = |failures: Vec<String>| Checked {
        failures,
        ran: false,
        ended: None,
        checks: Vec::new(),
        idle: Vec::new(),
    };
    // Invariant 1: the front end accepts what the grammar generator
    // produced, without panicking.
    let parsed = match std::panic::catch_unwind(|| parse(source)) {
        Ok(Ok(f)) => f,
        Ok(Err(e)) => {
            failures.push(format!(
                "{tag}parse rejected a well-formed program:\n  {e}\n  source:\n{source}\n  {}",
                repro
            ));
            return stopped(failures);
        }
        Err(p) => {
            failures.push(format!(
                "{tag}front end panicked: {}\n  source:\n{source}\n  {}",
                panic_text(&p),
                repro
            ));
            return stopped(failures);
        }
    };

    // Invariant 2: every for form is present, in order, with the
    // element names the comprehension declared.
    let mut got = Vec::new();
    collect_for_forms(&parsed.statements, &mut got);
    if got.len() != expected.len() || !got.iter().zip(expected).all(|(a, b)| same(a, b)) {
        failures.push(format!("{tag}for forms differ.\n  expected: {expected:?}\n  got:      {got:?}\n  source:\n{source}\n  {}", repro));
        return stopped(failures);
    }

    // Invariant 3: the pretty-printer reaches a fixed point in one
    // step, and its output parses to the same for forms.
    let printed = pp_file(&parsed);
    match parse(&printed) {
        Ok(again) => {
            let reprinted = pp_file(&again);
            if reprinted != printed {
                failures.push(format!("{tag}pretty-printer is not a fixed point.\n  first:\n{printed}\n  second:\n{reprinted}\n  {}", repro));
                return stopped(failures);
            }
            let mut got2 = Vec::new();
            collect_for_forms(&again.statements, &mut got2);
            if got2.len() != got.len() || !got2.iter().zip(&got).all(|(a, b)| same(a, b)) {
                failures.push(format!("{tag}reparse of printed form changed the for forms.\n  printed:\n{printed}\n  {}", repro));
                return stopped(failures);
            }
        }
        Err(e) => {
            failures.push(format!(
                "{tag}printed form does not parse: {e}\n  printed:\n{printed}\n  source:\n{source}\n  {}",
                repro
            ));
            return stopped(failures);
        }
    }

    // Invariant 4: the compiler never panics. It either lowers every
    // for form (one child program per traversal, one producer entry
    // per binding) or returns a sentence naming the offending form.
    match std::panic::catch_unwind(|| {
        polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default())
    }) {
        Ok(Ok(k)) => {
            let mut lowered = 0;
            count_lowered(k.program(), &mut lowered);
            if lowered != expected.len() {
                failures.push(format!("{tag}compiled program lowered {lowered} for forms but the source has {}.\n  source:\n{source}\n  {}", expected.len(), repro));
            }
        }
        Ok(Err(e)) => {
            if cryptic(&e.to_string()) || !e.to_string().contains("for ") {
                failures.push(format!("{tag}compiler error is cryptic or does not name the for form: {e}\n  source:\n{source}\n  {}", repro));
            }
        }
        Err(p) => failures.push(format!(
            "{tag}compiler panicked: {}\n  source:\n{source}\n  {}",
            panic_text(&p),
            repro
        )),
    }

    // Invariant 5: a compiled program's traversals activate and cycle
    // without panicking, and two hosts of the same source produce the
    // same trace (T1). Bounded so a wide comprehension stays cheap.
    let run = || -> Result<Vec<String>, String> {
        let mut k =
            polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default())
                .map_err(|e| e.to_string())?;
        k.put_coordinates(&[3]);
        let mut trace = Vec::new();
        run_traversals_bounded(&mut k, 0, &mut trace)?;
        Ok(trace)
    };
    let first = std::panic::catch_unwind(run);
    let mut ran = false;
    let mut ended = None;
    match first {
        Err(p) => failures.push(format!(
            "{tag}traversal runtime panicked: {}\n  source:\n{source}\n  {}",
            panic_text(&p),
            repro
        )),
        Ok(Err(e)) => {
            if cryptic(&e) {
                failures.push(format!(
                    "{tag}cryptic runtime error: {e}\n  source:\n{source}\n  {}",
                    repro
                ));
            }
            ended = Some(e);
        }
        Ok(Ok(trace_a)) => {
            ran = true;
            if let Ok(Ok(trace_b)) = std::panic::catch_unwind(run)
                && trace_a != trace_b
            {
                failures.push(format!(
                    "{tag}T1 violated, two hosts diverged.\n  source:\n{source}\n  {}",
                    repro
                ));
            }
            // Invariant 6: and the same on every engine, when the
            // caller asks for the sweep.
            if sweep {
                for detail in engine_failures(source, true, false).0 {
                    failures.push(format!("{tag}{detail}\n  source:\n{source}\n  {repro}"));
                }
            }
        }
    }
    Checked {
        failures,
        ran,
        ended,
        checks: Vec::new(),
        idle: Vec::new(),
    }
}

/// The engines a sweep compares with the interpreter running every
/// node's own body (cones off), which is the oracle.
fn sweep_engines() -> Vec<polydat::Engine> {
    use polydat::{Engine, JitMode, Provenance};
    let mut engines = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        engines.push(Engine::Native(Provenance::Raw));
        engines.push(Engine::PureNative(Provenance::Auto));
    }
    engines
}

/// What one engine made of a program: the bounded trace of its
/// traversals, and every tuple of its first traversal when asked for.
struct Observed {
    trace: Vec<String>,
    /// `None` when the tuples were not asked for, or an activation
    /// could not be built to read one from.
    tuples: Option<Vec<String>>,
}

/// Compile `source` on `engine`, walk its traversals bounded, and with
/// `list` read every tuple of the first one. The outer error is a
/// panic's text, the inner one a refusal or a failure in a sentence.
fn observe(
    source: &str,
    engine: polydat::Engine,
    list: bool,
) -> Result<Result<Observed, String>, String> {
    use polydat::KernelError;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut k = match polydat::dsl::compile(
            source,
            &polydat::dsl::CompileOptions::default().engine(engine),
        ) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => return Err("refused".to_string()),
            Err(e) => return Err(format!("compile: {e}")),
        };
        k.put_coordinates(&[3]);
        let mut trace = Vec::new();
        run_traversals_bounded(k.as_mut(), 0, &mut trace)?;
        let tuples = if list {
            list_tuples(k.as_mut()).ok()
        } else {
            None
        };
        Ok(Observed { trace, tuples })
    }))
    .map_err(|p| panic_text(&p))
}

/// The most tuples [`list_tuples`] reads. The generator keeps its
/// comprehensions well below it.
const MAX_LISTED: usize = 20_000;

/// Every tuple the first traversal of `k` dispenses, each as text, in
/// dispense order.
fn list_tuples(k: &mut dyn polydat::Kernel) -> Result<Vec<String>, String> {
    let stream = k.traverse(0)?;
    if stream.len() > MAX_LISTED {
        return Err(format!(
            "the traversal dispenses {} tuples, more than the {MAX_LISTED} a probe lists",
            stream.len()
        ));
    }
    (0..stream.len())
        .map(|i| Ok(format!("{:?}", stream.activation(i)?.bindings)))
        .collect()
}

/// Invariant 6 — a composed program traverses the same on every engine.
///
/// Invariant 5 above runs one source twice and compares the traces,
/// which is T1: two hosts of the same program agree. Both runs were the
/// interpreter's, so nothing here ever asked a compiled tier what a
/// `for` does — and a traversal is where the engines have the most to
/// disagree about, since a body is a child program compiled in its own
/// right and an activation binds its coordinates through the same
/// kernel surface the parent uses.
///
/// The interpreter with no cones is the oracle; under `sweep` every
/// other engine walks the same bounded traversals and must produce the
/// same trace, and with `list` the same tuples of the first traversal
/// in the same order. A tier that declines the program says so
/// (`KernelError::Refused`) and is skipped; a tier that accepts it and
/// answers differently is the finding. Returns the findings and the
/// oracle's tuples.
fn engine_failures(source: &str, sweep: bool, list: bool) -> (Vec<String>, Option<Vec<String>>) {
    use polydat::{Engine, JitMode};
    let mut out = Vec::new();

    // A program whose value is not a function of its inputs is not
    // comparable by value — `random`, a clock, a counter.
    let deterministic =
        match polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default()) {
            Ok(k) => k.program().is_deterministic(),
            Err(_) => return (out, None),
        };
    if !deterministic {
        return (out, None);
    }

    let want = match observe(source, Engine::Interpreter(JitMode::Off), list) {
        Ok(Ok(seen)) => seen,
        // The oracle itself declined or failed; invariants 4 and 5
        // judged that, and there is nothing to compare against.
        _ => return (out, None),
    };
    // Pure native carries no `None` (engines.md §3.3): its refusal of
    // one is accepted only where the oracle's trace holds a `None`.
    let may_be_none = want.trace.iter().any(|t| t.contains("None"));

    for engine in sweep_engines().into_iter().filter(|_| sweep) {
        match observe(source, engine, list) {
            Ok(Ok(got)) => {
                if got.trace != want.trace {
                    out.push(format!(
                        "I6: {engine} traverses differently from the interpreter:\n  \
                         interpreter: {:?}\n  {engine}: {:?}",
                        want.trace, got.trace
                    ));
                }
                if got.tuples != want.tuples {
                    out.push(format!(
                        "I6: {engine} dispenses different tuples from the interpreter:\n  \
                         interpreter: {:?}\n  {engine}: {:?}",
                        want.tuples, got.tuples
                    ));
                }
            }
            // Declined, or failed the way the oracle would have.
            Ok(Err(_)) => {}
            // Pure native cannot carry a `None`, and one reaching it is
            // "a panic naming the extern, the tripwire of the rule,
            // never a wrong value" (engines.md §3.3). Whether an extern
            // is ever set is the host's, not the program's, so this
            // cannot be decided at build and refused there — the
            // tripwire *is* the decline, and the message says to run
            // the program on `native` instead. Not a finding: it is
            // the rule holding.
            Err(p)
                if matches!(engine, Engine::PureNative(_))
                    && may_be_none
                    && p.contains("cannot carry a `None`") => {}
            Err(p) => out.push(format!(
                "I6: {engine} panicked traversing a program the interpreter walked: {p}"
            )),
        }
    }
    (out, want.tuples)
}

/// Activate every traversal of `k` (recursing into activations' own
/// traversals), running at most a few activations and cycles of each,
/// and append every pulled output's display form to `trace`.
fn run_traversals_bounded(
    k: &mut dyn polydat::Kernel,
    depth: usize,
    trace: &mut Vec<String>,
) -> Result<(), String> {
    const MAX_ACTIVATIONS: usize = 6;
    const MAX_CYCLES: u64 = 3;
    if depth > 4 {
        return Ok(());
    }
    let n = k.traversals().len();
    for t in 0..n {
        let stream = k.traverse(t)?;
        let outputs: Vec<String> = stream
            .traversal()
            .program
            .own_output_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        for a in 0..stream.len().min(MAX_ACTIVATIONS) {
            let mut act = stream.activation(a)?;
            for c in 0..act.cycle_count().min(MAX_CYCLES) {
                let kernel = act.cycle(c);
                for name in &outputs {
                    trace.push(format!(
                        "{t}/{a}/{c} {name}={}",
                        kernel.pull(name).to_display_string()
                    ));
                }
            }
            act.cycle(0);
            run_traversals_bounded(act.kernel.as_mut(), depth + 1, trace)?;
        }
    }
    Ok(())
}

/// Every tuple of the one traversal of an auxiliary program, on the
/// interpreter.
fn list_aux(source: &str) -> Result<Vec<String>, String> {
    use polydat::{Engine, JitMode};
    match observe(source, Engine::Interpreter(JitMode::Off), true) {
        Ok(Ok(Observed {
            tuples: Some(tuples),
            ..
        })) => Ok(tuples),
        Ok(Ok(_)) => Err("its tuples could not be listed".to_string()),
        Ok(Err(e)) => Err(e),
        Err(p) => Err(format!("panicked: {p}")),
    }
}

/// The tuples `got` of the planned traversal of `source`, against the
/// space it orders (the module's header describes the invariants).
/// Returns the failures, each starting with `tag`, and the names of
/// the comparisons made.
fn check_probe(
    source: &str,
    probe: &Probe,
    got: &[String],
    tag: &str,
) -> (Vec<String>, Vec<&'static str>) {
    let mut failures = Vec::new();
    let mut checks = Vec::new();
    match probe.reference.as_ref().map(|r| (r, list_aux(r))) {
        Some((reference, Ok(all))) => {
            checks.push(match (probe.uncut, probe.count) {
                (true, _) => "probe: untruncated order, a permutation of the space",
                (false, Some(_)) => "probe: truncated order, its count of distinct tuples",
                (false, None) => "probe: truncated order, a part of the space",
            });
            let mut pool: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
            for t in &all {
                *pool.entry(t.as_str()).or_default() += 1;
            }
            let mut over: Vec<&str> = Vec::new();
            for t in got {
                match pool.get_mut(t.as_str()) {
                    Some(left) if *left > 0 => *left -= 1,
                    _ => over.push(t),
                }
            }
            let about = |what: String| {
                format!(
                    "{tag}probe: {what}\n  dispensed ({}): {got:?}\n  the space ({}): \
                     {all:?}\n  source:\n{source}\n  the space's source:\n{reference}",
                    got.len(),
                    all.len()
                )
            };
            if !over.is_empty() {
                over.truncate(8);
                failures.push(about(format!(
                    "the traversal dispenses tuples the unordered space does not hold, or \
                     holds fewer times: {over:?}"
                )));
            } else if probe.uncut && got.len() != all.len() {
                failures.push(about(
                    "no order of the header truncates, and its tuples are not a permutation \
                     of the unordered space: some are missing"
                        .to_string(),
                ));
            } else if let Some(n) = probe.count
                && got.len() != n.min(all.len())
            {
                failures.push(about(format!(
                    "the order asks for {n} of {} tuples and dispensed {}",
                    all.len(),
                    got.len()
                )));
            }
        }
        Some((reference, Err(e))) => failures.push(format!(
            "{tag}probe: the header ran, and the same clauses under its filters and no \
             order did not: {e}\n  source:\n{source}\n  the space's source:\n{reference}"
        )),
        None => {
            if let Some(n) = probe.count {
                checks.push("probe: continuous space, the sampled count");
                if got.len() != n {
                    failures.push(format!(
                        "{tag}probe: a continuous space sampled to {n} dispensed {} \
                         tuples\n  source:\n{source}",
                        got.len()
                    ));
                }
            }
        }
    }
    if let Some(terse) = &probe.terse {
        checks.push("probe: keyword order against its /n form");
        match list_aux(terse) {
            Ok(t) if t == got => {}
            Ok(t) => failures.push(format!(
                "{tag}probe: a keyword order dispenses differently from its `/n` form.\n  \
                 keyword: {got:?}\n  `/n`: {t:?}\n  source:\n{source}\n  `/n` source:\n{terse}"
            )),
            Err(e) => failures.push(format!(
                "{tag}probe: a keyword order ran and its `/n` form did not: {e}\n  \
                 source:\n{source}\n  `/n` source:\n{terse}"
            )),
        }
    }
    (failures, checks)
}

/// A program holding a refused statement is refused with the message
/// the statement earns: by the interpreter's front end, without a
/// panic, and under `sweep` by every other engine's build too. Each
/// failure starts with `tag`.
fn check_refusal(source: &str, needle: &str, sweep: bool, tag: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let mut judge = |who: &str, outcome: Result<Result<(), String>, String>| match outcome {
        Ok(Err(e)) if e.contains(needle) && !cryptic(&e) => {}
        Ok(Err(e)) => failures.push(format!(
            "{tag}refusal: {who} refused the program, but not with `{needle}`: {e}\n  \
             source:\n{source}"
        )),
        Ok(Ok(())) => failures.push(format!(
            "{tag}refusal: {who} accepted a program that must be refused with \
             `{needle}`\n  source:\n{source}"
        )),
        Err(p) => failures.push(format!(
            "{tag}refusal: {who} panicked on a program that must be refused with \
             `{needle}`: {p}\n  source:\n{source}"
        )),
    };
    judge(
        "the interpreter",
        std::panic::catch_unwind(|| {
            polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default())
                .map(|_| ())
                .map_err(|e| e.to_string())
        })
        .map_err(|p| panic_text(&p)),
    );
    if sweep {
        for engine in sweep_engines() {
            judge(
                &engine.to_string(),
                std::panic::catch_unwind(|| {
                    polydat::dsl::compile(
                        source,
                        &polydat::dsl::CompileOptions::default().engine(engine),
                    )
                    .map(|_| ())
                    .map_err(|e| e.to_string())
                })
                .map_err(|p| panic_text(&p)),
            );
        }
    }
    failures
}

/// Byte-level mutations of well-formed programs.
fn mutate(rng: &mut Rng, src: &str) -> String {
    let mut chars: Vec<char> = src.chars().collect();
    let edits = 1 + rng.range(4);
    const INSERT: &[char] = &[
        '{', '}', '(', ')', '[', ']', ',', '"', '\'', '.', 'f', 'o', 'r', ' ', '\n', '=', ':', '/',
        '#', '<', '&', '|', '_', '0',
    ];
    for _ in 0..edits {
        if chars.is_empty() {
            break;
        }
        let at = rng.range(chars.len());
        match rng.range(4) {
            0 => {
                chars.remove(at);
            }
            1 => chars.insert(at, INSERT[rng.range(INSERT.len())]),
            2 => chars[at] = INSERT[rng.range(INSERT.len())],
            _ => {
                // Duplicate a slice: exercises repeated `for` and unbalanced braces.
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

fn run_mutation_pass(seed: u64, iterations: usize) -> Vec<String> {
    const MAX: usize = 8;
    let mut failures = Vec::new();
    let mut rng = Rng::new(seed ^ 0x5EED_F0F0);
    for i in 0..iterations {
        if failures.len() >= MAX {
            failures.push(format!("[seed {seed:#x}] … stopping after {MAX} failures"));
            break;
        }
        let mut g = Gen::new(rng.next_u64());
        let (clean, _) = g.program();
        let source = mutate(&mut rng, &clean);
        let tag = format!("[seed {seed:#x}] iteration {i}: ");
        let repro = format!(
            "reproduce: FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test -p polydat --test suite fuzz_for_syntax::mutated",
            i + 1
        );
        failures.extend(check_mutant(&source, &tag, &repro));
    }
    failures
}

/// The mutant invariants over one damaged program. Each failure starts
/// with `tag` and ends with `repro`.
fn check_mutant(source: &str, tag: &str, repro: &str) -> Vec<String> {
    let mut failures = Vec::new();
    // Invariant: no stage panics, and every error is a sentence.
    let outcome = std::panic::catch_unwind(|| {
        let parsed = parse(source)?;
        let printed = pp_file(&parsed);
        // A parse that succeeds must print to something that parses.
        parse(&printed).map_err(|e| {
            format!("printed form of a parsed mutant does not parse: {e}\n  printed:\n{printed}")
        })?;
        polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default())
            .map_err(|e| e.to_string())
    });
    match outcome {
        Err(p) => failures.push(format!(
            "{tag}panic on mutant: {}\n  source:\n{source}\n  {}",
            panic_text(&p),
            repro
        )),
        Ok(Err(e)) => {
            if cryptic(&e) || e.to_string().contains("printed form of a parsed mutant") {
                failures.push(format!("{tag}{e}\n  source:\n{source}\n  {}", repro));
            }
        }
        Ok(Ok(k)) => {
            // A mutant that compiles must have lowered exactly the
            // for forms it still contains.
            if let Ok(f) = parse(source) {
                let mut forms = Vec::new();
                collect_for_forms(&f.statements, &mut forms);
                let mut lowered = 0;
                count_lowered(k.program(), &mut lowered);
                if lowered != forms.len() {
                    failures.push(format!("{tag}mutant has {} for forms but {lowered} were lowered.\n  source:\n{source}\n  {}", forms.len(), repro));
                }
            }
        }
    }
    failures
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

#[test]
fn wellformed_for_programs_parse_print_and_are_declined() {
    let seed = env_u64("FUZZ_SEED", 0xF0A_5EED);
    let iterations = env_u64("FUZZ_ITERATIONS", 400) as usize;
    let failures = run_wellformed_pass(seed, iterations);
    assert!(
        failures.is_empty(),
        "fuzz invariants violated ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

#[test]
fn mutated_for_programs_never_panic() {
    let seed = env_u64("FUZZ_SEED", 0xF0A_5EED);
    let iterations = env_u64("FUZZ_ITERATIONS", 600) as usize;
    let failures = run_mutation_pass(seed, iterations);
    assert!(
        failures.is_empty(),
        "fuzz invariants violated ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

#[test]
fn generator_smoke() {
    // The generator itself must produce every form across a modest
    // sample, or the fuzz above is weaker than it looks.
    let mut rng = Rng::new(7);
    let (mut producers, mut traversals, mut over_producer) = (0, 0, 0);
    // How many programs hold each marker of a form.
    let markers: &[(&str, &str, usize)] = &[
        ("nested", "    for ", 5),
        ("where", " where ", 20),
        ("order", " order ", 20),
        ("zip", ") in ", 5),
        ("derived", ":= for sweep", 5),
        ("bracketed union", "[ for ", 5),
        ("keyword order", "(count=", 5),
        ("seeded order", "seed=", 5),
        ("computed range", "{fzlo}..{fzhi}", 3),
        ("computed step", "..{fzstep}", 3),
        ("outer wire", " in fzn", 2),
        ("outer wire as {name}", " in {fzn}", 2),
        ("string wire", "fznums", 3),
        ("composed name", "{fzlimit_{", 3),
        ("cursor projection", ".partitions", 5),
        ("measure", "uniform01()", 3),
        ("dependent range", "..(1 + {", 3),
        ("computed range, bare", " in fzlo..", 3),
        ("dependent range, bare", "..(1 + k", 3),
        ("outer wire in a predicate", "{fzcap}", 3),
    ];
    let mut seen = vec![0usize; markers.len()];
    for _ in 0..300 {
        let mut g = Gen::new(rng.next_u64());
        let (src, expected) = g.program();
        for e in &expected {
            match e {
                Expected::Producer { .. } => producers += 1,
                Expected::Traversal { .. } => traversals += 1,
                Expected::TraversalOverProducer { .. } => over_producer += 1,
            }
        }
        for (count, (_, marker, _)) in seen.iter_mut().zip(markers) {
            if src.contains(marker) {
                *count += 1;
            }
        }
    }
    let thin: Vec<String> = markers
        .iter()
        .zip(&seen)
        .filter(|((_, _, least), n)| *n <= least)
        .map(|((what, _, least), n)| format!("{what}={n} (wants more than {least})"))
        .collect();
    assert!(
        producers > 20 && traversals > 20 && over_producer > 5 && thin.is_empty(),
        "generator coverage too thin: producers={producers} traversals={traversals} \
         over_producer={over_producer} {}",
        thin.join(" ")
    );
}

/// The dimensions of [`ForPlan`], in the order [`plan_of`] reads them.
fn for_dimensions() -> Vec<(&'static str, usize)> {
    vec![
        ("form", FORMS.len()),
        ("depth", MAX_DEPTH + 1),
        ("source", SOURCES.len()),
        ("clause", CLAUSES.len()),
        ("where", PREDICATES.len()),
        ("cmp", CMP.len()),
        ("order", ORDERS),
        ("chain", CHAINS.len()),
        ("derive", DERIVES.len()),
        ("body", BODY_KINDS.len()),
        ("trivia", 2),
        ("refusal", REFUSALS.len() + 1),
    ]
}

fn plan_of(v: &[usize]) -> ForPlan {
    ForPlan {
        form: v[0],
        depth: v[1],
        source: v[2],
        clause: v[3],
        predicate: v[4],
        cmp: v[5],
        order: v[6],
        chain: v[7],
        derive: v[8],
        body: v[9],
        trivia: v[10],
        refusal: v[11],
    }
}

/// The dimensions of [`for_dimensions`] a program whose generator
/// recorded `used` has no construct for: `cmp` (5), `order` (6) and
/// `derive` (8).
fn idle_of(used: u32) -> Vec<usize> {
    [(USED_CMP, 5), (USED_ORDER, 6), (USED_DERIVE, 8)]
        .into_iter()
        .filter(|(bit, _)| used & bit == 0)
        .map(|(_, dimension)| dimension)
        .collect()
}

/// Every check of one planned combination under `seed`: the
/// well-formed invariants, the probe of the planned traversal, and the
/// combination's refusal. Returns the failures and whether the program
/// compiled and ran.
/// The positions a `for` expression takes as an operand, each with the
/// statement that writes the comprehension text `{c}` there: of a
/// binary operator on either side, of `-` and `!`, of a cast, under a
/// member access, as a call's argument and as a list's element. An item
/// of a list is written in parentheses, which group, since a bare list
/// source would end at its first comma there (polydat_grammar.md
/// §16.1); the printer writes the parentheses back only where that is
/// so.
const OPERAND_POSITIONS: &[(&str, &str)] = &[
    ("the left operand of `/`", "fzop := (for {c}) / 6"),
    ("the right operand of `+`", "fzop := 1 + (for {c})"),
    ("the operand of `-`", "fzop := -(for {c})"),
    ("the operand of `!`", "fzop := !(for {c})"),
    ("the operand of a cast", "fzop := (for {c}) as u64"),
    ("the base of a member access", "fzop := (for {c}).fzm"),
    ("a call's argument", "fzop := fzf((for {c}), 2)"),
    ("a list's element", "fzop := [(for {c}), 2]"),
];

/// A file with the spans of its tree dropped, so two parses of the same
/// tree written at different places compare equal.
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

/// The comprehension of each top-level `for` form of `source` that
/// writes one inline, as text.
fn top_level_comprehensions(source: &str) -> Vec<String> {
    let Ok(parsed) = parse(source) else {
        return Vec::new();
    };
    parsed
        .statements
        .iter()
        .filter_map(|s| match s {
            Statement::Binding(b) => match &b.value {
                Expr::For(src) => Some(&**src),
                _ => None,
            },
            Statement::For(f) => Some(&f.source),
            _ => None,
        })
        // A traversal over a bound producer names it, which is no
        // comprehension of its own.
        .filter(|src| matches!(src.kind, ForSourceKind::Comprehension(_)))
        .map(|src| src.to_text())
        .collect()
}

/// Each top-level comprehension of `source` written as a `for`
/// expression in every operand position ([`OPERAND_POSITIONS`]), held to
/// the round trip with its value written out: the statement parses, and
/// its printed form parses to the same tree, with spans dropped. Only
/// the parse and the printer are judged; the compiler refuses most of
/// these statements, since a `for` expression is a producer.
fn check_operand_positions(source: &str, tag: &str) -> Vec<String> {
    let mut failures = Vec::new();
    for c in top_level_comprehensions(source) {
        for (position, form) in OPERAND_POSITIONS {
            let text = format!("{}\n", form.replace("{c}", &c));
            let Ok(first) = parse(&text) else {
                failures.push(format!(
                    "{tag}a `for` expression as {position} does not parse:\n{text}"
                ));
                continue;
            };
            let printed = pp_file(&first);
            match parse(&printed) {
                Ok(again) if shape(&again) == shape(&first) => {}
                Ok(again) => failures.push(format!(
                    "{tag}a `for` expression as {position}: parse(print(parse(src))) is not \
                     parse(src)\n  source:\n{text}  printed:\n{printed}  first:  {}\n  second: {}",
                    shape(&first),
                    shape(&again)
                )),
                Err(e) => failures.push(format!(
                    "{tag}a `for` expression as {position}: the printed form does not parse: \
                     {e}\n  source:\n{text}  printed:\n{printed}"
                )),
            }
        }
    }
    failures
}

fn check_planned(plan: ForPlan, seed: u64, sweep: bool) -> Checked {
    let mut g = Gen::planned(seed, plan);
    let (source, expected) = g.program();
    let tag = format!("seed {seed:#x}: ");
    let mut checked = check_wellformed(&source, &expected, false, &tag, "");
    checked
        .failures
        .extend(check_operand_positions(&source, &tag));
    checked
        .checks
        .push("operands: each `for` as an operand round trips");
    checked.idle = idle_of(g.used);
    // `FUZZ_TRACE` shows each planned program and how it ended.
    if std::env::var_os("FUZZ_TRACE").is_some() {
        eprintln!(
            "fuzz_for_syntax: {plan:?}\n{source}  -> {}",
            match &checked.ended {
                _ if checked.ran => "ran".to_string(),
                Some(e) => format!("ended: {e}"),
                None => "stopped at a violation".to_string(),
            }
        );
    }
    if checked.ran {
        // Invariant 6 with the planned traversal's tuples, which are
        // the first traversal's: the program has one at its top.
        let (findings, tuples) = engine_failures(&source, sweep, true);
        checked.failures.extend(
            findings
                .into_iter()
                .map(|f| format!("{tag}{f}\n  source:\n{source}")),
        );
        if let (Some(probed), Some(got)) = (&g.probed, tuples) {
            checked.checks.push(if sweep {
                "probe: tuples listed on every engine"
            } else {
                "probe: tuples listed on the interpreter"
            });
            let (failures, checks) = check_probe(&source, &probed.probe(), &got, &tag);
            checked.failures.extend(failures);
            checked.checks.extend(checks);
        }
    }
    // The refused statement goes into a program that is otherwise
    // accepted, so the refusal is the statement's.
    if checked.ran && plan.refusal > 0 {
        let (refused, _) = Gen::refusing(seed, plan).program();
        let needle = REFUSALS[plan.refusal - 1].1;
        checked
            .failures
            .extend(check_refusal(&refused, needle, sweep, &tag));
        checked
            .checks
            .push("refusal: the statement refused by its message");
    }
    checked
}

#[test]
fn every_planned_form_parses_and_matches() {
    // One program per value of each dimension, through every check of
    // a combination on the interpreter, so a plan the generator cannot
    // honour fails here rather than only in the manual superfuzz.
    let dims = for_dimensions();
    let widest = dims.iter().map(|d| d.1).max().unwrap_or(1);
    let mut failures = Vec::new();
    for i in 0..widest {
        let v: Vec<usize> = dims.iter().map(|d| i % d.1).collect();
        let plan = plan_of(&v);
        let tag = format!("{plan:?}: ");
        for f in check_planned(plan, i as u64, false).failures {
            failures.push(format!("{tag}{f}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn every_refusal_is_refused_inside_a_program_that_runs() {
    // Each refused statement in a plain traversal that is known to run
    // without it, the depths taken in turn, so every refusal is
    // checked whatever the planned combinations around it do.
    let mut failures = Vec::new();
    for refusal in 1..=REFUSALS.len() {
        let depth = refusal % (MAX_DEPTH + 1);
        let plan = ForPlan {
            form: 2,
            depth,
            source: 0,
            clause: 0,
            predicate: 0,
            cmp: 0,
            order: 0,
            chain: 0,
            derive: 0,
            body: 0,
            trivia: refusal % 2,
            refusal,
        };
        let checked = check_planned(plan, refusal as u64, false);
        let tag = format!("{plan:?}: ");
        if !checked.ran {
            failures.push(format!(
                "{tag}the plain program did not run: {:?}",
                checked.ended
            ));
        }
        failures.extend(checked.failures.into_iter().map(|f| format!("{tag}{f}")));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn every_continuous_source_is_sampled_to_its_count() {
    // Each continuous source kind under each order, alone and
    // unfiltered: the combination the sampled-count check needs, held
    // here whatever the superfuzz's design pairs it with. An order
    // that samples to a count must dispense that count; every other
    // order is refused in a sentence, which the invariants judge.
    let mut failures = Vec::new();
    // The continuous source kinds of `SOURCES`.
    for (source, kind) in SOURCES.iter().enumerate().skip(18).take(3) {
        let mut counted = 0;
        for order in 1..ORDERS {
            let plan = ForPlan {
                form: 2,
                depth: 0,
                source,
                clause: 0,
                predicate: 0,
                cmp: 0,
                order,
                chain: 0,
                derive: 0,
                body: 1,
                trivia: 0,
                refusal: 0,
            };
            let checked = check_planned(plan, (source * ORDERS + order) as u64, false);
            let tag = format!("{plan:?}: ");
            failures.extend(checked.failures.into_iter().map(|f| format!("{tag}{f}")));
            if checked
                .checks
                .contains(&"probe: continuous space, the sampled count")
            {
                counted += 1;
            }
        }
        // Eleven orders sample to a count of tuples: `halton`, `sobol`,
        // `lhs` and `shuffle` with `/n`, and their seven keyword forms.
        assert_eq!(
            counted, 11,
            "{kind} was sampled to a count under {counted} orders"
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

/// The name of each `order` value of [`ForPlan::order`]: none, each
/// strategy bare and with `/n`, and each keyword form.
fn order_names() -> Vec<String> {
    std::iter::once("none".to_string())
        .chain(STRATEGIES.iter().map(|s| s.to_string()))
        .chain(STRATEGIES.iter().map(|s| format!("{s}/n")))
        .chain(KEYWORD_ORDERS.iter().map(|(text, _, _)| text.to_string()))
        .collect()
}

/// Whether `order` (an index of [`order_names`]) samples a continuous
/// space to a count of tuples: `halton`, `sobol`, `lhs` and `shuffle`
/// with `/n`, and their keyword forms with a count.
fn samples_to_count(order: usize) -> bool {
    const SAMPLING: &[&str] = &["halton", "sobol", "lhs", "shuffle", "space_filling"];
    let bare = STRATEGIES.len();
    if (bare + 1..=2 * bare).contains(&order) {
        SAMPLING.contains(&STRATEGIES[order - 1 - bare])
    } else if order > 2 * bare {
        let (text, cut, _) = KEYWORD_ORDERS[order - 1 - 2 * bare];
        cut == Cut::Count && SAMPLING.iter().any(|s| text.starts_with(s))
    } else {
        false
    }
}

/// The strategy of `order` (an index of [`order_names`]) as its name,
/// or `None` for no order.
fn strategy_of(order: usize) -> Option<&'static str> {
    let bare = STRATEGIES.len();
    match order {
        0 => None,
        o if o <= bare => Some(STRATEGIES[o - 1]),
        o if o <= 2 * bare => Some(STRATEGIES[o - 1 - bare]),
        o => {
            let text = KEYWORD_ORDERS[o - 1 - 2 * bare].0;
            Some(&text[..text.find('(').unwrap_or(text.len())])
        }
    }
}

/// Whether `order` takes only a cartesian input: `diagonal`,
/// `antidiagonal`, `extrema` and `shells`, in every form.
fn cartesian_only(order: usize) -> bool {
    strategy_of(order)
        .is_some_and(|s| ["diagonal", "antidiagonal", "extrema", "shells"].contains(&s))
}

/// Whether the chain `w o w o`, `where p order s where q order s`, is
/// refused under `order`: when `s` selects from the shape (`halton`,
/// `sobol`, `lhs`, `extrema`, `shells`, `diagonal`, `antidiagonal`) and
/// the first order is untruncated (bare, or by keyword with no count),
/// the outer order reads through the filter and the untruncated order
/// under it (comprehension_forms.md §7.4 O1) to two filters, one over
/// the other, and V5 looks through one filter layer only (§5 V5). A
/// truncated first order is an axis of its own (O2), and a strategy that
/// selects from the sequence (`lex`, `reverse_lex`, `shuffle`) reads
/// through nothing.
fn refuses_nested_filters(order: usize) -> bool {
    const FROM_THE_SHAPE: &[&str] = &[
        "halton",
        "sobol",
        "lhs",
        "extrema",
        "shells",
        "diagonal",
        "antidiagonal",
    ];
    let bare = STRATEGIES.len();
    let counted = order > bare && order <= 2 * bare
        || order > 2 * bare && KEYWORD_ORDERS[order - 1 - 2 * bare].1 != Cut::None;
    !counted && strategy_of(order).is_some_and(|s| FROM_THE_SHAPE.contains(&s))
}

/// The superfuzz's space: [`for_dimensions`] with their values named,
/// the generator's idle dimensions under base seed `base` as its
/// predictor, and its rules:
///
/// - a continuous source (an interval or a measure) has no tuples until
///   an order samples it to a count, so a program holding one under any
///   other order is refused (V8) and never runs: those pairs are
///   forbidden;
/// - `source`, `order` and `body` interact (whether the source has an
///   index function decides the order written, and a `fold` or a
///   reducer body reads the tuples in the order dispensed), as do
///   `source`, `clause` and `order` (a zip or a union changes which
///   sources have one, which is how the orders over a cartesian of
///   scope sources were found wanting): each group is covered three
///   ways.
fn for_space(base: u64) -> super::common::superfuzz::Space {
    use super::common::superfuzz::{Space, seed_for};
    // The continuous source kinds of `SOURCES`.
    const CONTINUOUS: std::ops::RangeInclusive<usize> = 18..=20;
    Space::new("superfuzz_for_syntax", &for_dimensions())
        .seeded(base)
        .names("form", FORMS)
        .names("source", SOURCES)
        .names("clause", CLAUSES)
        .names("where", PREDICATES)
        .names("cmp", CMP)
        .names("order", order_names())
        .names("chain", CHAINS)
        .names("derive", DERIVES)
        .names("body", BODY_KINDS.iter().map(|k| format!("kind {k}")))
        .names("trivia", ["plain", "commented"])
        .names(
            "refusal",
            std::iter::once("none").chain(REFUSALS.iter().map(|r| r.1)),
        )
        .forbid(|p| match p.of(2, 6) {
            Some((source, order)) if CONTINUOUS.contains(&source) && !samples_to_count(order) => {
                Some("a continuous source runs only under an order that samples it to a count")
            }
            _ => None,
        })
        .forbid(|p| match p.of(3, 6) {
            Some((clause, order))
                if [REPEATED, UNION].contains(&clause) && cartesian_only(order) =>
            {
                Some(
                    "repeated names and a bracketed union are unions, and this strategy requires a \
                     cartesian input",
                )
            }
            _ => None,
        })
        .forbid(|p| match p.of(2, 3) {
            Some((source, REPEATED)) if CONTINUOUS.contains(&source) => {
                Some("repeated names over a continuous source unite continuous members")
            }
            _ => None,
        })
        .forbid(|p| match p.of(6, 7) {
            Some((order, 4)) if refuses_nested_filters(order) => Some(
                "under the chain `w o w o` a strategy that selects from the shape reads through the untruncated first order to a filter over a filter, which V5 refuses (comprehension_forms.md §7.4 O1, §5 V5)",
            ),
            _ => None,
        })
        .exclude(|p| match p.of(0, 8) {
            Some((form, _)) if form != 1 && form != 4 => Some(
                "only the derived forms write the planned derivation; another form meets one \
                 only in a nested body, by chance",
            ),
            _ => None,
        })
        .exclude(|p| match p.of(2, 6) {
            Some((source, order)) if LIST_SOURCES.contains(&source) && order > 0 => Some(
                "a list source has no index function, so every order over it is written as lex",
            ),
            _ => None,
        })
        .exclude(|p| match p.of(6, 7) {
            Some((0, chain)) if [2, 3, 4].contains(&chain) => {
                Some("a chain that requires an order writes one, so it never holds no order")
            }
            _ => None,
        })
        .exclude(|p| match p.of3(2, 3, 6) {
            Some((source, clause, order))
                if order > 0
                    && !INDEXED.contains(&source)
                    && [0, REPEATED, UNION].contains(&clause) =>
            {
                Some(
                    "a source with no index function, in a clause that keeps it, has every order \
                     written as lex",
                )
            }
            _ => None,
        })
        .interacting(&["source", "order", "body"])
        .interacting(&["source", "clause", "order"])
        .predict(move |v, key| {
            let mut g = Gen::planned(seed_for(base, key, 0), plan_of(v));
            g.program();
            idle_of(g.used)
        })
}

/// MANUAL — every dimension of the generator, by design: the covering
/// set of `common::superfuzz` (every pair, the interacting triples, and
/// the neighbours of each sole cover), or with `SUPERFUZZ_MODE=deep`
/// that set and random combinations after it:
///
/// ```text
/// cargo nextest run -p polydat --run-ignored only -E 'test(/superfuzz_for_syntax/)' --no-capture
/// ```
#[test]
#[ignore = "manual superfuzz — the covering set by default; run with `--run-ignored only`"]
fn superfuzz_for_syntax() {
    use super::common::superfuzz;
    let base = env_u64("FUZZ_SEED", 0xF0A_5EED);
    let seeds = superfuzz::seeds_per_combination();
    // Every combination sweeps the engines unless `FUZZ_ENGINE_SWEEP`
    // sets a stride over combinations; 0 turns the sweep off.
    let stride = env_u64("FUZZ_ENGINE_SWEEP", 1);
    superfuzz::cover(for_space(base), |c| {
        let plan = plan_of(&c.values);
        let sweep = stride != 0 && c.index % stride == 0;
        let mut outcome = superfuzz::Outcome::default();
        for k in 0..seeds {
            let seed = superfuzz::seed_for(base, c.key, k);
            let checked = check_planned(plan, seed, sweep);
            outcome.effective |= checked.ran;
            outcome.idle = checked.idle;
            outcome.violations.extend(checked.failures);
            outcome.checks.extend(checked.checks);
            let (source, _) = Gen::planned(seed, plan).program();
            let mutant = mutate(&mut Rng::new(seed ^ 0x5EED_F0F0), &source);
            let tag = format!("seed {seed:#x} mutant: ");
            outcome.violations.extend(check_mutant(&mutant, &tag, ""));
        }
        outcome
    });
}

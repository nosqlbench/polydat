// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Fuzz coverage for the tile grammar (polytile.md §2).
//!
//! A grammar-directed generator emits random tile statements over every
//! body form and encoding, with random delimiters and sigils, holes with
//! random expressions, declared types, formats, and raw flags,
//! projections with separators and nesting, branches on conditions of
//! every value kind, empty or zero and not, doubled-open
//! escapes, and static text drawn from characters the delimiters could
//! collide with. Invariants: the front end accepts the program, the
//! parsed pieces match what was emitted, the pretty-printer reaches a
//! fixed point, the template renderer inverts the template parser, and
//! the compiler lowers the tile to a wire that renders the same on
//! every engine, or declines by name. A mutation pass checks that no
//! stage panics on damaged input and that every error is a sentence.
//!
//! `FUZZ_SEED` and `FUZZ_ITERATIONS` follow the other fuzzers.
//!
//! The ignored `superfuzz_tile_syntax` enumerates the generator's
//! dimensions instead of drawing them: the six delimiter pairs, the
//! four sigils, strict and instring each on or off, the four
//! encodings, the three body forms, the directive nesting depth 0 to
//! 2, projection or branch as the nesting directive, the projection
//! comprehensions of [`COMPREHENSIONS`] (literal, zipped, united,
//! generator, wire, continuous and producer sources, with filters and
//! orders, unions, products and repeated names whose clauses read
//! wires of the scope, and quoted strings of multi-byte text holding
//! keywords, commas, brackets and escaped quotes, a composed name, and
//! ranges whose bounds and step are bare names),
//! a separator or none, an else or none, the hole expressions
//! of [`EXPRS`] (coordinates, computed wires, literal constants, a
//! `const`, externs with no value, members of a record binding and of
//! a call, a constant fixed at initialization into a constant
//! parameter, a `fold` and a stdlib reducer), no type or each of six, no
//! format or each of six, raw or not, the nine static words (one of
//! multi-byte text), a
//! doubled-open escape or none, the layout of [`LAYOUTS`] (free text,
//! or under the `json` encoding a JSON document with each hole at a
//! value position or inside a string), and the refusal of
//! [`REFUSALS`], or none. A combination fixes each of those choices
//! everywhere the generator makes it, and the tile nests to exactly
//! the planned depth; the remaining choices (extra static words, piece
//! order, literals) come from the combination's seed. Both generators
//! keep the escape out of a block body whose open delimiter holds a
//! bracket, since a block body must balance. Each combination's
//! program goes through the well-formed invariants, the engine sweep,
//! and one mutation, and through five checks of its own:
//!
//! - **A declared wire is known.** Every wire the program declares is
//!   a wire of the tile's scope, which a hole reads wherever it
//!   stands, in a projection body too (polytile.md §5.3, §5.4): a
//!   program that ends at `unknown wire` naming one is a violation.
//!   `x` and `a_3`, which the program declares after the tile, are
//!   among them.
//! - **A hole whose wire is `None`** (polytile.md §4.3, §7.2). When
//!   the planned hole reads an extern with no value, bare, the tile
//!   must render as the same tile with each hole replaced by what a
//!   `None` writes where it stands: `null` at a JSON value position,
//!   nothing inside a JSON string or under another encoding. Where a
//!   hole stands follows the JSON string state of the static text
//!   before it, which begins inside a string in a tile declared
//!   `instring`, so text that closes that string puts the holes after
//!   it at value positions. A raw hole writes what a hole that is not
//!   raw writes, and a format or a declared type never applies to a
//!   `None`, so a hole is `null` at a JSON value position and nothing
//!   elsewhere under any declared type and format, raw or not. The
//!   extern set shows in the tile when its hole is unformatted and
//!   untyped. The interpreter,
//!   the closure tier and native agree by the sweep, and pure native,
//!   which carries no `None`, must refuse the read and render nothing.
//! - **A refusal.** When the program renders, the combination's
//!   refused hole replaces the planned one, or its refused tile (a
//!   `@for` whose predicate the build cannot build, at the top of the
//!   tile and nested) follows the program, and every engine must then
//!   refuse the program with the message the hole or the tile earns.
//! - **The tuples of a `for`** (polytile.md §5.4). When the program
//!   renders and holds a projection, the combination's comprehension
//!   is projected by a tile and traversed by a `for` statement, each
//!   writing one array per tuple of every element it binds, and the
//!   two must agree on the interpreter and, under the sweep, on every
//!   engine. A comprehension the `for` does not traverse (a generator
//!   call over a per-cycle wire, which only a projection reads) is not
//!   compared; `every_comprehension_projects_the_tuples_a_for_yields`
//!   requires the ones whose clauses read wires to be.
//! - **A predicate's unknown name** (comprehension_forms.md §5 V3). When
//!   the program holds a projection, the combination's comprehension
//!   with `where {k} > fznosuch` added, a bare word nothing supplies,
//!   and with `where {k} > {fznosuch}`, must be refused by a tile's
//!   projection and by a `for` statement over the same text, under no
//!   pragma, with the one V3 refusal naming the name, on the
//!   interpreter and, under the sweep, on every engine.
//!
//! The combinations are chosen by design ([`tile_space`] and
//! `common::superfuzz`): every pair of values of two dimensions in a
//! tile that exercises both (a directive's values need a depth, a
//! projection's a projection, an `else` a branch, and a JSON layout the
//! `json` encoding, so those pairs are excluded by rule and the tile's
//! shapes say which a combination exercises), the triples of the groups
//! marked as interacting, and a neighbour of each sole cover. That
//! covering set is the default run, and fails on what it could not make
//! render, by name; `SUPERFUZZ_MODE=deep` adds random combinations, and
//! `SUPERFUZZ_FOCUS=expr=<a new hole>` runs one value against the
//! covering set of the rest.
//! `SUPERFUZZ_SEEDS` is the number of seeds run per combination
//! (default 1), `FUZZ_SEED` is the base seed, and `FUZZ_ENGINE_SWEEP`
//! is the stride over combinations of the engine sweep (default 1,
//! every combination; 0 turns it off).

use polydat::dsl::ast::{PolydatFile, Statement, TileOptions, TilePiece};
use polydat::dsl::pprint::pp_file;
use polydat::dsl::tile::{parse_template, render_template};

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

/// The shape the generator emitted, for comparison against the parse.
#[derive(Debug, Clone, PartialEq)]
enum Shape {
    Static,
    Hole {
        typed: bool,
        formatted: bool,
        raw: bool,
    },
    Projection {
        sep: bool,
        body: Vec<Shape>,
    },
    Branch {
        has_else: bool,
        then: Vec<Shape>,
        otherwise: Vec<Shape>,
    },
}

const DELIMS: &[(&str, &str)] = &[
    ("${", "}"),
    ("<%", "%>"),
    ("{{", "}}"),
    ("[[", "]]"),
    ("<<", ">>"),
    ("$(", ")"),
];
const SIGILS: &[&str] = &["@", "#", "%%", "::"];
const TYPES: &[&str] = &["u64", "f64", "str", "bool", "i64", "json"];
const FORMATS: &[&str] = &[".2", "05", ">8", "<4", ".3", "x"];
/// Hole expressions over the wires [`Gen::program`] declares: the
/// coordinate, computed wires, a string and a number literal, a
/// `const`, a projection's element, externs with no value, bare and
/// under a node that takes a `None` itself, a signed number, the
/// one wire a hole declared `i64` takes, and the forms 0.15.0 added: a
/// member of a record binding and of a call, a constant fixed at
/// initialization (an extern captured by a `const`) feeding a node's
/// constant parameter, a `fold` with a partial-application step, and a
/// stdlib reducer over a `for` with a hole in its map; and the forms
/// 0.19.0 added: a stream's count, a fold carried over a stream, and
/// the short form of a fold's map.
const EXPRS: &[&str] = &[
    "cycle",
    "hash(cycle)",
    "a + b",
    "mod(x, 10)",
    "hashed_id(input: cycle, bound: 10)",
    "\"quoted } text\"",
    "if x > 1 { 1 } else { 2 }",
    "temp_c + s",
    "k",
    "7",
    "limit",
    UNSET,
    UNSET_STR,
    "default_or(unset, 9)",
    "to_i64(cycle)",
    "rec.hour",
    "date_components(cycle * 3600000).day",
    "shuffle(cycle, size: late_n)",
    "fold(for i in 0..3, u64_add(_, _), cycle)",
    "sum_of(for i in 1..4, map: to_f64(_)) + 0.5",
    "tl_n + cycle",
    "tl_total + 1",
    "fold(for i in 0..3, u64_add(_, _), cycle, map: i * 2)",
];
/// The hole that reads a `u64` extern with no value.
const UNSET: &str = "unset";
/// The hole that reads a `str` extern with no value.
const UNSET_STR: &str = "unset_s";
/// The values the None check sets the two externs to, each text that
/// nothing else in a generated tile holds.
const SENTINEL: u64 = 424_242;
const SENTINEL_STR: &str = "QZQZ";
const STATIC_WORDS: &[&str] = &[
    "plain",
    "INSERT INTO t",
    "\"key\": ",
    "a,b,c",
    " { nested } ",
    "50% off",
    "x=1;",
    "tail ",
    "café ü 日本",
];

/// Tile encodings: none, and the three the header names.
const ENCODINGS: &[Option<&str>] = &[None, Some("json"), Some("text"), Some("csv")];
/// Body forms: a brace block, a heredoc, a quoted string.
const BODY_FORMS: &[&str] = &["block", "heredoc", "string"];
/// The comprehensions a projection draws from, each with the elements
/// it binds, as the holes of a JSON array. Each binds `k`, which a hole
/// may read, but for the second. `{n}` is a small number the seed
/// picks.
const COMPREHENSIONS: &[(&str, &str)] = &[
    // The four the generator has always drawn: a range, a cartesian,
    // a filter, a producer.
    ("k in 1..{n}", "${k}"),
    ("s in 0..4, t in 10,20", "${s}, ${t}"),
    ("k in 1..9 where {k} > {n}", "${k}"),
    ("sweep", "${k}"),
    // A generator source: an expression over the enclosing scope.
    ("k in hash_range(cycle, 100)", "${k}"),
    ("k in json_array(\"a\", \"b\"), j in 0..2", "${k}, ${j}"),
    // A wire of the enclosing scope, a string of tokens.
    ("k in words", "${k}"),
    // Lists: words, and integers mixed with floats.
    ("k in load,read,warm", "${k}"),
    ("k in [1, 2.5, {n}]", "${k}"),
    // A zip, a bracketed union, and repeated names.
    ("(k, j) in (0..3, 5..8)", "${k}, ${j}"),
    ("[ for k in 1..3, for k in 7..9 ]", "${k}"),
    ("k in 10, j in 1..3, k in 100, j in 5..7", "${k}, ${j}"),
    // Explicit orders: keyword and seeded, and chained modifiers.
    ("k in 1..9 order shuffle(count=3, seed={n})", "${k}"),
    (
        "k in 1..9 where {k} > 2 where {k} < 8 order reverse_lex",
        "${k}",
    ),
    // Continuous sources under a sampling order.
    ("k in 0.0..1.0 order halton/3", "${k}"),
    ("k in normal(0, 1) order lhs(count=2, seed={n})", "${k}"),
    // A derivation of a producer, and derivations whose modifiers chain:
    // two `where`s, which conjoin (comprehension_forms.md §7.2 F1), and a
    // `where` after an `order`.
    ("sweep where {k} > 1 order lex/2", "${k}"),
    ("sweep where {k} > 0 where {k} < 3", "${k}"),
    ("sweep order reverse_lex where {k} > 1", "${k}"),
    // Quoted strings of multi-byte text holding the keywords, commas,
    // and brackets a comprehension splits at, and quotes escaped inside
    // them, in the source and in the predicate. Where the directive
    // stands inside a JSON string the generator writes its header as
    // JSON string text, so these escapes are escaped once more.
    (
        "k in [\"é\", \"a where b\", \"it's\", 'it\\'s', \"say \\\"hi\\\"\", \"p, [q]\"] where {k} != \"日本 order x\"",
        "${k}",
    ),
    // A composed name: `a_{b}` reads `b`, then the wire it spells.
    ("k in {a_{b}}", "${k}"),
    // Clauses that read wires of the scope, each its own: a union
    // over two wires, which bind one name, a product of two, repeated
    // names over wires, and a zip beside a wire.
    ("[ for k in a, for k in b ]", "${k}"),
    ("k in a, j in b", "${k}, ${j}"),
    ("k in a, j in 1..3, k in b, j in 5..7", "${k}, ${j}"),
    ("(k, j) in (0..2, 3..5), i in b", "${k}, ${j}, ${i}"),
    // Ranges whose bounds and step are bare names, which read the wire
    // or the earlier element they name as a placeholder does
    // (comprehension_forms.md §3.1.4): a wire, an earlier element, a
    // step, and a name in an expression.
    ("k in 0..b, j in k..=b", "${k}, ${j}"),
    ("k in a..{n} step s", "${k}"),
    ("k in 0..(b + 1), j in {k}..b", "${k}, ${j}"),
];
/// How the planned pieces are laid out: as free text, or, under the
/// `json` encoding, as the members of a JSON object with each hole at
/// a value position, or inside a string. Under another encoding the
/// two JSON layouts are the free one.
const LAYOUTS: &[&str] = &["free text", "json value position", "inside a json string"];
/// What a refusal of [`REFUSALS`] changes in a program that renders
/// without it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Refused {
    /// Every hole's declared type.
    Type,
    /// Every hole's expression, which replaces the planned one.
    Expr,
    /// A tile statement appended to the program, whose `@for` holds the
    /// refused predicate.
    Tile,
}

/// What the compiler refuses, each with a part of the message it must
/// be refused with: a hole's declared type, a hole's expression, or a
/// tile whose `@for` predicate the build cannot build.
const REFUSALS: &[(Refused, &str, &str)] = &[
    (
        Refused::Type,
        "String",
        "`String` is no longer a type keyword; write `str`",
    ),
    (
        Refused::Type,
        "Str",
        "`Str` is no longer a type keyword; write `str`",
    ),
    (
        Refused::Type,
        "Json",
        "`Json` is no longer a type keyword; write `json`",
    ),
    (
        Refused::Type,
        "Ext",
        "`Ext` is no longer a type keyword; write `ext`",
    ),
    (Refused::Type, "bogus", "unknown type 'bogus'"),
    (Refused::Expr, "nowhere", "unknown wire"),
    (Refused::Expr, "nofn(cycle)", "unknown function"),
    // A record where a hole wants one value, and a hole outside a
    // function position.
    (Refused::Expr, "rec", "`rec` is a record"),
    (
        Refused::Expr,
        "f64_add(1.0, _)",
        "has a hole `_`, so it is a function, and only a function-typed module parameter takes one",
    ),
    (Refused::Expr, "rec.nope", "and no member `nope`"),
    // A `@for` predicate the build cannot build over its elements'
    // types, refused when the tile is built (comprehension_forms.md
    // §10.7.0): an unknown function, a type error and a division by a
    // written `0`; and a predicate that is no expression; at the top of
    // a tile and nested in another projection.
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzi in 0..3 where nosuch({fzi}) > 1 {${fzi}}]\"\n",
        "predicate `nosuch({fzi}) > 1`: unknown function: 'nosuch' in 'nosuch({fzi})'",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzi in 0..3 where {fzi} + -1 > 0 {${fzi}}]\"\n",
        "`({fzi} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzi in 0..3 where {fzi} / 0 > 1 {${fzi}}]\"\n",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzi in 0..3 where {fzi} ++ 1 {${fzi}}]\"\n",
        "the predicate `{fzi} ++ 1` is no expression: expected expression, got `+`",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzj in 1..3 {@for fzi in 0..{fzj} where nosuch({fzi}) > 1 {${fzi}}}]\"\n",
        "predicate `nosuch({fzi}) > 1`: unknown function: 'nosuch' in 'nosuch({fzi})'",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzj in 1..3 {@for fzi in 0..{fzj} where {fzi} + -1 > 0 {${fzi}}}]\"\n",
        "`({fzi} + (-1))` is over a u64 and an i64, and no integer type holds every value of both",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzj in 1..3 {@for fzi in 0..{fzj} where {fzi} / 0 > 1 {${fzi}}}]\"\n",
        "u64_div by the constant 0 has no answer for any input: a quotient by zero does not exist",
    ),
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzj in 1..3 {@for fzi in 0..{fzj} where {fzi} ++ 1 {${fzi}}}]\"\n",
        "the predicate `{fzi} ++ 1` is no expression: expected expression, got `+`",
    ),
    // A member's placeholder in a `@for` predicate: a projection's
    // predicate sees only its elements.
    (
        Refused::Tile,
        "tile fz_rt := \"[@for fzi in 0..3 where {fzi} > {rec.day} {${fzi}}]\"\n",
        "predicate placeholder `{rec.day}` names a wire outside the comprehension; a \
         projection's predicate sees only its elements",
    ),
];
/// The conditions a branch draws: a comparison, an extern with no value,
/// and a wire of each kind [`PREAMBLE`] declares, empty or zero and
/// not, so every engine is held to the language's one truth rule for
/// each (polydat_grammar.md §7.2, polytile.md §5.8): an empty string,
/// `"0"` and `"false"`, an empty JSON array, JSON object, byte string
/// or vector, JSON `null` and a JSON zero or `"0"`, a zero number of
/// each width (`-0.0` and an `f32` `-0.0` among them), and `false`, are
/// false, and the same kinds holding something, and `NaN`, are true.
/// [`truth_sweep_failures`] holds `if(…)`, `&&`, `||`, `!` and a
/// `where` predicate to the branch over each.
const CONDITIONS: &[&str] = &[
    "x > 1", "unset", "cond_es", "cond_s", "cond_s0", "cond_sf", "cond_ej", "cond_j", "cond_eo",
    "cond_o", "cond_jn", "cond_jz", "cond_js", "cond_jt", "cond_eb", "cond_b", "cond_ev", "cond_v",
    "cond_zu", "cond_u", "cond_zi", "cond_i", "cond_zf", "cond_nz", "cond_f", "cond_nan",
    "cond_zw", "cond_w", "cond_bf", "cond_bt",
];
/// The conditions of [`CONDITIONS`] that are true on every cycle: what a
/// branch with no `else` at a JSON value position draws, since a false
/// one there writes no value and leaves the document without one.
const TRUE_CONDITIONS: &[&str] = &[
    "cond_s", "cond_j", "cond_o", "cond_jt", "cond_b", "cond_v", "cond_u", "cond_i", "cond_f",
    "cond_nan", "cond_w", "cond_bt",
];
/// The deepest directive nesting the generator emits.
const MAX_DEPTH: usize = 2;
/// Directives that nest: a projection and a branch.
const DIRECTIVES: &[&str] = &["projection", "branch"];

struct Gen {
    rng: Rng,
    opts: TileOptions,
    encoding: Option<&'static str>,
    /// Index into [`BODY_FORMS`], chosen before any piece so that a
    /// static knows whether it sits in a block body.
    body_form: usize,
    /// The superfuzz's fixed choices, or `None` for the random
    /// generator.
    plan: Option<TilePlan>,
    /// Whether every hole is the plan's refused one.
    refusing: bool,
    /// Under the `json` encoding, whether the static text emitted so
    /// far leaves the template inside a JSON string, by the rule the
    /// parser and the lowering follow (polytile.md §2.2, §4.3): a
    /// directive there has its header written as JSON string text.
    in_json_string: bool,
    /// Whether a header was written as JSON string text with an escape
    /// in it. A block body is captured as JSON read from outside every
    /// string (polytile.md §2.1), and such a header, inside a string
    /// only because an `instring` tile begins in one, is not, so that
    /// tile's body is written as a heredoc instead.
    escaped_header: bool,
}

/// One combination of the superfuzz's dimensions. Each field fixes a
/// choice the random generator otherwise draws, everywhere it draws
/// it.
#[derive(Clone, Copy, Debug)]
struct TilePlan {
    /// Index into [`DELIMS`].
    delims: usize,
    /// Index into [`SIGILS`].
    sigil: usize,
    strict: bool,
    in_string: bool,
    /// Index into [`ENCODINGS`].
    encoding: usize,
    /// Index into [`BODY_FORMS`].
    body_form: usize,
    /// Directive nesting, `0..=MAX_DEPTH`; the tile nests exactly this
    /// deep.
    depth: usize,
    /// Index into [`DIRECTIVES`], the directive on the nesting spine.
    directive: usize,
    /// Index into [`COMPREHENSIONS`].
    comprehension: usize,
    sep: bool,
    has_else: bool,
    /// Index into [`EXPRS`].
    expr: usize,
    /// 0 untyped, else `TYPES[ty - 1]`.
    ty: usize,
    /// 0 unformatted, else `FORMATS[format - 1]`.
    format: usize,
    raw: bool,
    /// Index into [`STATIC_WORDS`], the first word of every static.
    word: usize,
    /// Whether every static carries a doubled-open escape.
    escape: bool,
    /// Index into [`LAYOUTS`].
    layout: usize,
    /// 0 no refusal, else `REFUSALS[refusal - 1]`.
    refusal: usize,
}

impl TilePlan {
    /// Whether the tile is laid out as a JSON document.
    fn json_layout(&self) -> bool {
        self.layout > 0 && ENCODINGS[self.encoding] == Some("json")
    }
}

impl Gen {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (open, close) = DELIMS[rng.range(DELIMS.len())];
        let sigil = SIGILS[rng.range(SIGILS.len())];
        let strict = rng.coin(20);
        let encoding = ENCODINGS[rng.range(ENCODINGS.len())];
        let in_string = rng.coin(10);
        let body_form = rng.range(BODY_FORMS.len());
        Gen {
            rng,
            opts: TileOptions {
                open: open.into(),
                close: close.into(),
                sigil: sigil.into(),
                strict,
                in_string,
            },
            encoding,
            body_form,
            plan: None,
            refusing: false,
            in_json_string: encoding == Some("json") && in_string,
            escaped_header: false,
        }
    }

    fn planned(seed: u64, plan: TilePlan) -> Self {
        let (open, close) = DELIMS[plan.delims];
        Gen {
            rng: Rng::new(seed),
            opts: TileOptions {
                open: open.into(),
                close: close.into(),
                sigil: SIGILS[plan.sigil].into(),
                strict: plan.strict,
                in_string: plan.in_string,
            },
            encoding: ENCODINGS[plan.encoding],
            body_form: plan.body_form,
            plan: Some(plan),
            refusing: false,
            in_json_string: ENCODINGS[plan.encoding] == Some("json") && plan.in_string,
            escaped_header: false,
        }
    }

    /// Follow `text`, emitted as static text, in the JSON string state.
    fn note_static(&mut self, text: &str) {
        if self.encoding == Some("json") {
            self.in_json_string = json_string_after(self.in_json_string, text);
        }
    }

    /// `header` as it is written where the next directive stands: as
    /// JSON string text, its backslashes and quotes escaped, inside a
    /// JSON string, and as it is elsewhere.
    fn header(&mut self, header: &str) -> String {
        if self.in_json_string && header.contains(['\\', '"']) {
            self.escaped_header = true;
            header.replace('\\', "\\\\").replace('"', "\\\"")
        } else {
            header.to_string()
        }
    }

    /// A planned generator whose every hole is `REFUSALS[refusal - 1]`
    /// where that refuses a hole. It draws nothing for the change, so the
    /// rest of the program is the one [`Gen::planned`] makes.
    fn refusing(seed: u64, plan: TilePlan) -> Self {
        Gen {
            refusing: plan.refusal > 0 && REFUSALS[plan.refusal - 1].0 != Refused::Tile,
            ..Gen::planned(seed, plan)
        }
    }

    /// The program of [`Gen::refusing`], with the tile statement of a
    /// refusal that appends one after it.
    fn refused_program(seed: u64, plan: TilePlan) -> String {
        let (program, _) = Gen::refusing(seed, plan).program();
        match REFUSALS[plan.refusal - 1] {
            (Refused::Tile, tile, _) => format!("{program}{tile}"),
            _ => program,
        }
    }

    /// Static text that never contains the open delimiter, the sigil
    /// followed by a directive word, or a bare brace that would break a
    /// block body; braces are allowed only balanced.
    ///
    /// The doubled-open escape goes on after the open delimiter is
    /// stripped, so it reaches the output: always when a plan asks for
    /// it, and on a 15% coin in the random generator. A block body is
    /// captured by balancing its brackets (polytile.md §2.2), so a
    /// doubled open delimiter that holds a bracket would unbalance it;
    /// the escape of such a delimiter goes only in heredoc and string
    /// bodies.
    fn static_text(&mut self) -> String {
        let mut s = String::new();
        let n = 1 + self.rng.range(3);
        for i in 0..n {
            let w = match self.plan {
                Some(p) if i == 0 => STATIC_WORDS[p.word],
                _ => self.rng.pick(STATIC_WORDS),
            };
            s.push_str(w);
            s.push(' ');
        }
        let strip = |s: &str, opts: &TileOptions| {
            s.replace(&opts.open, "")
                .replace(&format!("{}for", opts.sigil), "")
                .replace(&format!("{}if", opts.sigil), "")
        };
        let mut out = strip(&s, &self.opts);
        let escape = match self.plan {
            Some(p) => p.escape,
            None => self.rng.coin(15),
        };
        let bracketed = self.opts.open.contains(['{', '[', '}', ']']);
        if escape && !(BODY_FORMS[self.body_form] == "block" && bracketed) {
            out.push_str(&format!("{}{}lit ", self.opts.open, self.opts.open));
        }
        out
    }

    fn hole(&mut self) -> (String, Shape) {
        let (expr, ty, format, raw) = match self.plan {
            Some(p) => (
                EXPRS[p.expr],
                (p.ty > 0).then(|| TYPES[p.ty - 1]),
                (p.format > 0).then(|| FORMATS[p.format - 1]),
                p.raw,
            ),
            None => {
                let expr = self.rng.pick(EXPRS);
                let typed = self.rng.coin(30);
                let formatted = self.rng.coin(30);
                let raw = self.rng.coin(20);
                let ty = typed.then(|| self.rng.pick(TYPES));
                let format = formatted.then(|| self.rng.pick(FORMATS));
                (expr, ty, format, raw)
            }
        };
        let (expr, ty) = match self.plan {
            Some(p) if self.refusing => match REFUSALS[p.refusal - 1] {
                (Refused::Type, keyword, _) => (expr, Some(keyword)),
                // Bare, so that no declared type is judged before
                // the expression is.
                (Refused::Expr, refused, _) => (refused, None),
                // A refused tile changes no hole ([`Gen::refusing`]).
                (Refused::Tile, _, _) => (expr, ty),
            },
            _ => (expr, ty),
        };
        let (typed, formatted) = (ty.is_some(), format.is_some());
        let mut inner = expr.to_string();
        if let Some(ty) = ty {
            inner.push_str(&format!(": {ty}"));
        }
        if let Some(format) = format {
            inner.push_str(&format!(" | {format}"));
        }
        if raw {
            inner.push('!');
        }
        (
            format!("{}{}{}", self.opts.open, inner, self.opts.close),
            Shape::Hole {
                typed,
                formatted,
                raw,
            },
        )
    }

    fn comprehension(&mut self) -> String {
        let kind = match self.plan {
            Some(p) => p.comprehension,
            None => self.rng.range(COMPREHENSIONS.len()),
        };
        COMPREHENSIONS[kind]
            .0
            .replace("{n}", &(2 + self.rng.range(5)).to_string())
    }

    fn pieces(&mut self, depth: usize) -> (String, Vec<Shape>) {
        let mut text = String::new();
        let mut shapes = Vec::new();
        let n = 1 + self.rng.range(4);
        for _ in 0..n {
            match self.rng.range(if depth > 0 { 6 } else { 4 }) {
                0 | 1 => {
                    let s = self.static_text();
                    self.note_static(&s);
                    text.push_str(&s);
                    shapes.push(Shape::Static);
                }
                2 | 3 => {
                    let (h, s) = self.hole();
                    text.push_str(&h);
                    shapes.push(s);
                }
                4 => self.projection(depth - 1, &mut text, &mut shapes),
                _ => self.branch(depth - 1, &mut text, &mut shapes),
            }
        }
        (text, shapes)
    }

    /// Nested pieces: the planned ones under a plan, else random.
    fn body(&mut self, depth: usize) -> (String, Vec<Shape>) {
        if self.plan.is_some() {
            self.planned_pieces(depth)
        } else {
            self.pieces(depth)
        }
    }

    fn projection(&mut self, depth: usize, text: &mut String, shapes: &mut Vec<Shape>) {
        let comp = self.comprehension();
        let sep = match self.plan {
            Some(p) => p.sep,
            None => self.rng.coin(40),
        };
        let header = self.header(&format!(
            "for {comp}{}",
            if sep { " sep \", \"" } else { "" }
        ));
        // The body begins in the string state at the directive, and the
        // text after it continues from that state.
        let at = self.in_json_string;
        let (body, body_shapes) = self.body(depth);
        self.in_json_string = at;
        text.push_str(&format!("{}{header} {{{}}}", self.opts.sigil, body));
        shapes.push(Shape::Projection {
            sep,
            body: body_shapes,
        });
    }

    fn branch(&mut self, depth: usize, text: &mut String, shapes: &mut Vec<Shape>) {
        let at = self.in_json_string;
        let (then, then_shapes) = self.body(depth);
        self.in_json_string = at;
        let has_else = match self.plan {
            Some(p) => p.has_else,
            None => self.rng.coin(50),
        };
        let (otherwise, else_shapes) = if has_else {
            let otherwise = self.body(depth);
            self.in_json_string = at;
            otherwise
        } else {
            (String::new(), Vec::new())
        };
        let cond = self.rng.pick(CONDITIONS);
        text.push_str(&format!("{}if {cond} {{{}}}", self.opts.sigil, then));
        if has_else {
            text.push_str(&format!(" {}else {{{}}}", self.opts.sigil, otherwise));
        }
        shapes.push(Shape::Branch {
            has_else,
            then: then_shapes,
            otherwise: else_shapes,
        });
    }

    /// The planned pieces `depth` levels above the innermost: a static
    /// and a hole, and while `depth` allows, the planned directive over
    /// the next level, in a rotation the seed picks. Every directive
    /// body is planned in turn, so the tile nests exactly `depth` deep.
    fn planned_pieces(&mut self, depth: usize) -> (String, Vec<Shape>) {
        let directive = self.plan.map_or(0, |p| p.directive);
        let slots = if depth > 0 { 3 } else { 2 };
        let first = self.rng.range(slots);
        let mut text = String::new();
        let mut shapes = Vec::new();
        for k in 0..slots {
            match (first + k) % slots {
                0 => {
                    let s = self.static_text();
                    self.note_static(&s);
                    text.push_str(&s);
                    shapes.push(Shape::Static);
                }
                1 => {
                    let (h, s) = self.hole();
                    text.push_str(&h);
                    shapes.push(s);
                }
                _ if directive == 0 => self.projection(depth - 1, &mut text, &mut shapes),
                _ => self.branch(depth - 1, &mut text, &mut shapes),
            }
        }
        (text, shapes)
    }

    /// The planned pieces `depth` levels above the innermost as the
    /// members of a JSON object, without its braces: a string holding
    /// a static, the hole at a value position or inside a string as
    /// the layout says, and while `depth` allows, the planned
    /// directive over an object of the next level, in a rotation the
    /// seed picks.
    fn planned_members(&mut self, plan: TilePlan, depth: usize) -> (String, Vec<Shape>) {
        let slots = if depth > 0 { 3 } else { 2 };
        let first = self.rng.range(slots);
        let sigil = self.opts.sigil.clone();
        let mut members = Vec::new();
        let mut shapes = Vec::new();
        for k in 0..slots {
            if k > 0 {
                self.note_static(", ");
            }
            match (first + k) % slots {
                0 => {
                    let text = self
                        .static_text()
                        .replace('\\', "\\\\")
                        .replace('"', "\\\"");
                    let member = format!("\"s{k}\": \"{text}\"");
                    self.note_static(&member);
                    members.push(member);
                    shapes.push(Shape::Static);
                }
                1 => {
                    // A hole whose expression holds a quote would end
                    // the string around it, so it stays at a value
                    // position.
                    let (hole, shape) = self.hole();
                    members.push(if plan.layout == 2 && !hole.contains('"') {
                        self.note_static(&format!("\"h{k}\": \"in "));
                        self.note_static(" string\"");
                        format!("\"h{k}\": \"in {hole} string\"")
                    } else {
                        self.note_static(&format!("\"h{k}\": "));
                        format!("\"h{k}\": {hole}")
                    });
                    shapes.push(shape);
                }
                _ if plan.directive == 0 => {
                    self.note_static(&format!("\"d{k}\": [ "));
                    let comp = self.comprehension();
                    let sep = if plan.sep { " sep \", \"" } else { "" };
                    let header = self.header(&format!("for {comp}{sep}"));
                    let at = self.in_json_string;
                    self.note_static("{ ");
                    let (body, body_shapes) = self.planned_members(plan, depth - 1);
                    self.in_json_string = at;
                    self.note_static(" ]");
                    members.push(format!("\"d{k}\": [ {sigil}{header} {{ {{ {body} }} }} ]"));
                    shapes.push(Shape::Projection {
                        sep: plan.sep,
                        body: body_shapes,
                    });
                }
                _ => {
                    self.note_static(&format!("\"d{k}\": "));
                    let at = self.in_json_string;
                    self.note_static("{ ");
                    let (then, then_shapes) = self.planned_members(plan, depth - 1);
                    self.in_json_string = at;
                    // Without an `else`, the branch is the member's only
                    // value, so its condition is one that holds.
                    let cond = if plan.has_else {
                        self.rng.pick(CONDITIONS)
                    } else {
                        self.rng.pick(TRUE_CONDITIONS)
                    };
                    let mut text = format!("\"d{k}\": {sigil}if {cond} {{ {{ {then} }} }}");
                    let else_shapes = if plan.has_else {
                        self.note_static("{ ");
                        let (otherwise, else_shapes) = self.planned_members(plan, depth - 1);
                        self.in_json_string = at;
                        text.push_str(&format!(" {sigil}else {{ {{ {otherwise} }} }}"));
                        else_shapes
                    } else {
                        Vec::new()
                    };
                    members.push(text);
                    shapes.push(Shape::Branch {
                        has_else: plan.has_else,
                        then: then_shapes,
                        otherwise: else_shapes,
                    });
                }
            }
        }
        (members.join(", "), shapes)
    }

    /// A whole program with one tile and the wires its holes and
    /// projections read.
    fn program(&mut self) -> (String, Vec<Shape>) {
        let (body, shapes) = match self.plan {
            Some(p) if p.json_layout() => {
                let (members, shapes) = self.planned_members(p, p.depth);
                // A block body's braces are the object's own.
                if BODY_FORMS[self.body_form] == "block"
                    && !members.contains('\n')
                    && !self.escaped_header
                {
                    (members, shapes)
                } else {
                    (format!("{{ {members} }}"), shapes)
                }
            }
            Some(p) => self.planned_pieces(p.depth),
            None => self.pieces(MAX_DEPTH),
        };
        let mut header = String::from("tile t");
        if let Some(e) = self.encoding {
            header.push_str(&format!(" : {e}"));
        }
        let defaults = TileOptions::default();
        let mut opts = Vec::new();
        if self.opts.open != defaults.open || self.opts.close != defaults.close {
            opts.push(format!(
                "delims \"{}\" \"{}\"",
                self.opts.open, self.opts.close
            ));
        }
        if self.opts.sigil != defaults.sigil {
            opts.push(format!("sigil \"{}\"", self.opts.sigil));
        }
        if self.opts.strict {
            opts.push("strict".to_string());
        }
        if self.opts.in_string {
            opts.push("instring".to_string());
        }
        if !opts.is_empty() {
            header.push_str(&format!(" ({})", opts.join(", ")));
        }
        let body_form = match self.body_form {
            // A block body must be brace-balanced as a whole; wrap it.
            0 if !body.contains('\n') && !self.escaped_header => format!("{{ {body} }}"),
            0 if !body.contains('\n') => format!("<<<\n{body}\n>>>"),
            1 => format!("<<<\n{body}\n>>>"),
            _ => format!("\"{}\"", body.replace('\\', "\\\\").replace('"', "\\\"")),
        };
        let shapes = if body_form.starts_with('{') {
            // The wrapping braces become static text around the pieces.
            let mut s = vec![Shape::Static];
            s.extend(shapes);
            s.push(Shape::Static);
            s
        } else {
            shapes
        };
        let src = format!("{PREAMBLE}{header} := {body_form}\n{FOLLOWING}");
        (src, shapes)
    }
}

/// The wires every generated program declares before its tile, so
/// that each expression of [`EXPRS`] and each comprehension of
/// [`COMPREHENSIONS`] and each branch condition of [`CONDITIONS`]
/// resolves: the two externs with no value, a string wire, a `const`,
/// a record, an extern captured by a `const`, the operands, a
/// producer, and the conditions' wires. A projection
/// that binds `k` or `s` shadows the wire of that name.
const PREAMBLE: &str = "input cycle: u64\n\
    extern unset: u64\n\
    extern unset_s: str\n\
    extern words: str = \"a, b\"\n\
    const limit := 42\n\
    rec := date_components(cycle * 3600000)\n\
    extern late_e: u64 = 64\n\
    const late_n := late_e\n\
    extern tl_xs: stream(u64, keep: 4)\n\
    tl_n := stream_count(tl_xs)\n\
    tl_total := fold(for x in tl_xs, u64_add(_, _), 0)\n\
    a := mod(cycle, 7)\n\
    b := 3\n\
    s := 2\n\
    temp_c := 20\n\
    k := 5\n\
    sweep := for k in 1..3\n\
    cond_es := \"\"\n\
    cond_s := \"on\"\n\
    cond_ej := json_array()\n\
    cond_j := json_array(cycle)\n\
    cond_eo := json_object()\n\
    cond_o := json_object(json_with(\"k\", cycle))\n\
    cond_eb := bytes_from_hash(cycle, 0)\n\
    cond_b := bytes_from_hash(cycle, 2)\n\
    cond_ev := xxhash3_vec(cycle, 0)\n\
    cond_v := xxhash3_vec(cycle, 2)\n\
    cond_zi := to_i64(cycle * 0)\n\
    cond_zf := to_f64(cycle) * 0.0\n\
    cond_s0 := \"0\"\n\
    cond_sf := \"false\"\n\
    cond_jn := str_to_json(\"null\")\n\
    cond_jz := str_to_json(\"0\")\n\
    cond_js := str_to_json(\"\\\"0\\\"\")\n\
    cond_jt := str_to_json(\"0.5\")\n\
    cond_zu := cycle * 0\n\
    cond_u := cycle + 1\n\
    cond_i := to_i64(cycle + 1)\n\
    cond_nz := to_f64(cycle) * -1.0 * 0.0\n\
    cond_f := to_f64(cycle) + 0.5\n\
    cond_nan := sqrt(0.0 - to_f64(cycle) - 1.0)\n\
    cond_zw := __f64_to_f32(cond_nz)\n\
    cond_w := __f64_to_f32(cond_f)\n\
    cond_bf := __u64_to_bool(cycle * 0)\n\
    cond_bt := __u64_to_bool(cycle + 1)\n";

/// The wires every generated program declares after its tile, which
/// the tile reads wherever they stand (polytile.md §5.3): `x`, and
/// `a_3`, the wire the composed name `{a_{b}}` spells.
const FOLLOWING: &str = "x := hash(cycle)\na_3 := cycle + 1\n";

/// The wires a generated program declares: [`PREAMBLE`]'s, and
/// [`FOLLOWING`]'s.
const DECLARED: &[&str] = &[
    "cycle", "unset", "unset_s", "words", "limit", "a", "b", "a_3", "s", "temp_c", "k", "sweep",
    "rec", "late_e", "late_n", "x", "cond_es", "cond_s", "cond_ej", "cond_j", "cond_eo", "cond_o",
    "cond_eb", "cond_b", "cond_ev", "cond_v", "cond_zi", "cond_zf", "cond_s0", "cond_sf",
    "cond_jn", "cond_jz", "cond_js", "cond_jt", "cond_zu", "cond_u", "cond_i", "cond_nz", "cond_f",
    "cond_nan", "cond_zw", "cond_w", "cond_bf", "cond_bt",
];

fn parse(src: &str) -> Result<PolydatFile, String> {
    let tokens = polydat::dsl::lexer::lex(src)?;
    polydat::dsl::parser::parse(tokens)
}

/// Collapse adjacent statics, since the generator's static runs and the
/// block wrapper merge into single pieces.
fn normalize(shapes: &[Shape]) -> Vec<Shape> {
    let mut out: Vec<Shape> = Vec::new();
    for s in shapes {
        let s = match s {
            Shape::Projection { sep, body } => Shape::Projection {
                sep: *sep,
                body: normalize(body),
            },
            Shape::Branch {
                has_else,
                then,
                otherwise,
            } => Shape::Branch {
                has_else: *has_else,
                then: normalize(then),
                otherwise: normalize(otherwise),
            },
            other => other.clone(),
        };
        if matches!(s, Shape::Static) && matches!(out.last(), Some(Shape::Static)) {
            continue;
        }
        out.push(s);
    }
    out
}

fn shapes_of(pieces: &[TilePiece]) -> Vec<Shape> {
    pieces
        .iter()
        .map(|p| match p {
            TilePiece::Static(_) => Shape::Static,
            TilePiece::Hole(h) => Shape::Hole {
                typed: h.decl_type.is_some(),
                formatted: h.format.is_some(),
                raw: h.raw,
            },
            TilePiece::Projection { sep, body, .. } => Shape::Projection {
                sep: sep.is_some(),
                body: shapes_of(body),
            },
            TilePiece::Branch {
                then, otherwise, ..
            } => Shape::Branch {
                has_else: otherwise.is_some(),
                then: shapes_of(then),
                otherwise: otherwise.as_ref().map(|o| shapes_of(o)).unwrap_or_default(),
            },
        })
        .collect()
}

/// Statics in the generator are separated from directives by spaces the
/// parser keeps as statics; compare with statics collapsed on both sides.
fn strip_statics(shapes: &[Shape]) -> Vec<Shape> {
    shapes
        .iter()
        .filter(|s| !matches!(s, Shape::Static))
        .map(|s| match s {
            Shape::Projection { sep, body } => Shape::Projection {
                sep: *sep,
                body: strip_statics(body),
            },
            Shape::Branch {
                has_else,
                then,
                otherwise,
            } => Shape::Branch {
                has_else: *has_else,
                then: strip_statics(then),
                otherwise: strip_statics(otherwise),
            },
            other => other.clone(),
        })
        .collect()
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

fn run_wellformed_pass(seed: u64, iterations: usize) -> Vec<String> {
    const MAX: usize = 8;
    let mut failures = Vec::new();
    // The engine sweep is sampled — it compiles the program once more
    // per tier, and a tile body is compiled in its own right on top of
    // that. `FUZZ_ENGINE_SWEEP` is the stride; 0 turns it off.
    let stride = env_u64("FUZZ_ENGINE_SWEEP", 8) as usize;
    let mut rng = Rng::new(seed);
    for i in 0..iterations {
        if failures.len() >= MAX {
            failures.push(format!("[seed {seed:#x}] … stopping after {MAX} failures"));
            break;
        }
        let mut g = Gen::new(rng.next_u64());
        let (source, expected) = g.program();
        let tag = format!("[seed {seed:#x}] iteration {}: ", i);
        let repro = format!(
            "reproduce: FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test -p polydat --test suite fuzz_tile_syntax::wellformed",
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
    /// The tile's text on the default engine, when the program
    /// compiled and rendered, or the sentence it ended at.
    rendered: Result<String, String>,
    /// The further checks made, by the names the superfuzz reports.
    checks: Vec<&'static str>,
    /// The dimensions of [`tile_dimensions`], by index, whose value
    /// the tile holds no construct for.
    idle: Vec<usize>,
}

/// The well-formed invariants over one tile program and the shapes the
/// generator emitted for it. `sweep` runs the engine sweep. Each
/// failure starts with `tag` and ends with `repro`.
fn check_wellformed(
    source: &str,
    expected: &[Shape],
    sweep: bool,
    tag: &str,
    repro: &str,
) -> Checked {
    let (failures, rendered) = wellformed_failures(source, expected, sweep, tag, repro);
    Checked {
        failures,
        rendered,
        checks: Vec::new(),
        idle: Vec::new(),
    }
}

fn wellformed_failures(
    source: &str,
    expected: &[Shape],
    sweep: bool,
    tag: &str,
    repro: &str,
) -> (Vec<String>, Result<String, String>) {
    let mut failures = Vec::new();
    let stopped = || Err("stopped at a violation".to_string());
    let parsed = match std::panic::catch_unwind(|| parse(source)) {
        Ok(Ok(f)) => f,
        Ok(Err(e)) => {
            failures.push(format!(
                "{tag}parse rejected a well-formed tile:\n  {e}\n  source:\n{source}\n  {}",
                repro
            ));
            return (failures, stopped());
        }
        Err(p) => {
            failures.push(format!(
                "{tag}front end panicked: {}\n  source:\n{source}\n  {}",
                panic_text(&p),
                repro
            ));
            return (failures, stopped());
        }
    };
    let Some(Statement::Tile(t)) = parsed
        .statements
        .iter()
        .find(|s| matches!(s, Statement::Tile(_)))
    else {
        failures.push(format!(
            "{tag}no tile statement parsed.\n  source:\n{source}\n  {}",
            repro
        ));
        return (failures, stopped());
    };
    let got = strip_statics(&shapes_of(&t.pieces));
    let want = strip_statics(&normalize(expected));
    if got != want {
        failures.push(format!("{tag}pieces differ.\n  expected: {want:?}\n  got:      {got:?}\n  source:\n{source}\n  {}", repro));
        return (failures, stopped());
    }
    // Printer fixed point.
    let printed = pp_file(&parsed);
    match parse(&printed) {
        Ok(again) => {
            if pp_file(&again) != printed {
                failures.push(format!(
                    "{tag}pretty-printer is not a fixed point.\n  printed:\n{printed}\n  {}",
                    repro
                ));
                return (failures, stopped());
            }
        }
        Err(e) => {
            failures.push(format!(
                "{tag}printed form does not parse: {e}\n  printed:\n{printed}\n  {}",
                repro
            ));
            return (failures, stopped());
        }
    }
    // Template renderer inverts the template parser.
    let span = polydat::dsl::lexer::Span::new(1, 1);
    let encoding = t.encoding.as_deref();
    let rendered = render_template(&t.pieces, encoding, &t.options);
    match parse_template(&rendered, encoding, &t.options, span) {
        Ok(pieces) => {
            if render_template(&pieces, encoding, &t.options) != rendered {
                failures.push(format!("{tag}render/parse of template is not a fixed point.\n  rendered:\n{rendered}\n  {}", repro));
                return (failures, stopped());
            }
        }
        Err(e) => {
            failures.push(format!(
                "{tag}rendered template does not parse: {e}\n  rendered:\n{rendered}\n  {}",
                repro
            ));
            return (failures, stopped());
        }
    }
    // The compiler either lowers the tile to a wire that renders, or
    // errors in a sentence naming the tile. It never panics. A hole
    // whose declared type or format its expression cannot take, and a
    // `json` body that is no JSON document, take the error path; a
    // program that compiles must render without panicking.
    let mut rendered = stopped();
    match std::panic::catch_unwind(|| {
        let mut k = polydat::dsl::compile(source, &polydat::dsl::CompileOptions::default())
            .map_err(|e| e.to_string())?;
        k.put_coordinates(&[1]);
        Ok::<String, String>(k.pull("t").to_display_string())
    }) {
        Ok(Ok(text)) => {
            rendered = Ok(text);
            // And the same text on every engine, when the caller
            // asks for the sweep.
            if sweep {
                for detail in engine_render_failures(source) {
                    failures.push(format!("{tag}{detail}\n  source:\n{source}\n  {repro}"));
                }
            }
        }
        Ok(Err(e)) => {
            if cryptic(&e)
                || !e.contains("tile 't'")
                    && !e.contains("unknown wire")
                    && !e.contains("unknown function")
            {
                failures.push(format!("{tag}compiler error is cryptic or does not name the tile: {e}\n  source:\n{source}\n  {}", repro));
            }
            rendered = Err(e);
        }
        Err(p) => failures.push(format!(
            "{tag}compiler or renderer panicked: {}\n  source:\n{source}\n  {}",
            panic_text(&p),
            repro
        )),
    }
    (failures, rendered)
}

/// A tile renders the same on every engine.
///
/// The block above compiles once and throws the rendered string away —
/// it was asking whether the tile lowers and renders at all, on
/// whichever engine `compile` happens to build. A tile is a
/// projection body compiled in its own right, so which engine built it
/// is exactly the thing worth varying, and the rendered text is the
/// whole observable: one string per program, already the display form.
///
/// The interpreter with no cones is the oracle. A tier that declines
/// the program is skipped, and so is pure native's unset-extern trap,
/// which is the `None` rule holding rather than a disagreement
/// (engines.md §3.3 and §8's runtime exception).
fn engine_render_failures(source: &str) -> Vec<String> {
    use polydat::{Engine, JitMode, KernelError};
    let mut out = Vec::new();
    // Whether the program reads an extern [`PREAMBLE`] declares with no
    // value, the one `None` a generated tile reads.
    let reads_unset = source
        .strip_prefix(PREAMBLE)
        .is_some_and(|rest| rest.contains(UNSET));

    let deterministic =
        match polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default()) {
            Ok(k) => k.program().is_deterministic(),
            Err(_) => return out,
        };
    if !deterministic {
        return out;
    }

    let render_on = |engine: Engine| -> Result<Result<String, String>, String> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut k = match polydat::dsl::compile(
                source,
                &polydat::dsl::CompileOptions::default().engine(engine),
            ) {
                Ok(k) => k,
                Err(KernelError::Refused { .. }) => return Err("refused".to_string()),
                Err(e) => return Err(format!("compile: {e}")),
            };
            k.put_coordinates(&[1]);
            Ok(k.pull("t").to_display_string())
        }))
        .map_err(|p| panic_text(&p))
    };

    let want = match render_on(Engine::Interpreter(JitMode::Off)) {
        Ok(Ok(s)) => s,
        _ => return out,
    };

    for engine in sweep_engines() {
        match render_on(engine) {
            Ok(Ok(got)) if got == want => {}
            Ok(Err(_)) => {}
            Ok(Ok(got)) => out.push(format!(
                "{engine} renders the tile differently from the interpreter:\n  \
                 interpreter: {want:?}\n  {engine}: {got:?}"
            )),
            // The `None` tripwire, not a disagreement (engines.md §3.3):
            // on pure native, of a program that reads an extern the
            // preamble leaves unset.
            Err(p)
                if matches!(engine, Engine::PureNative(_))
                    && reads_unset
                    && p.contains("cannot carry a `None`") => {}
            Err(p) => out.push(format!(
                "{engine} panicked rendering a tile the interpreter rendered: {p}"
            )),
        }
    }
    out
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

/// Every value of a member whose key starts with `h`, at any depth of
/// a JSON document: the holes of a tile laid out by
/// [`Gen::planned_members`].
fn hole_values<'a>(doc: &'a serde_json::Value, out: &mut Vec<&'a serde_json::Value>) {
    match doc {
        serde_json::Value::Object(members) => {
            for (key, value) in members {
                if key.starts_with('h') {
                    out.push(value);
                } else {
                    hole_values(value, out);
                }
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| hole_values(v, out)),
        _ => {}
    }
}

/// Whether static JSON text that begins inside a string when
/// `in_string` is set ends inside one (polytile.md §4.3): a `"` outside
/// a string opens one, and inside one a `\` escapes the character after
/// it and an unescaped `"` closes it.
fn json_string_after(mut in_string: bool, text: &str) -> bool {
    let mut escaped = false;
    for c in text.chars() {
        if !in_string {
            in_string = c == '"';
        } else if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            in_string = false;
        }
    }
    in_string
}

/// `pieces` with every hole replaced by a raw hole of the text a hole whose wire is
/// `None` writes where it stands (polytile.md §4.3): `null` at a JSON
/// value position of a `json` tile, raw or not, and nothing inside a
/// JSON string or under another encoding, whatever the hole's declared
/// type and format, which never apply to a `None`. A hole stands where
/// the static text before it leaves the JSON string state, which begins
/// inside a string when the tile is `instring`; each static run is read
/// from that state, a directive's body begins in the state at the
/// directive, and the text after a directive continues from it.
fn none_written(pieces: &[TilePiece], json: bool, mut in_string: bool) -> Vec<TilePiece> {
    pieces
        .iter()
        .map(|piece| match piece {
            TilePiece::Static(s) => {
                if json {
                    in_string = json_string_after(in_string, s);
                }
                piece.clone()
            }
            // A raw hole of the text, rather than static text, so the
            // pieces around it are what they were: a nested body is
            // compiled from its text, which trims the blanks at the
            // ends of a block.
            TilePiece::Hole(h) => {
                let at_value = json && !in_string;
                let text = if at_value { "\"null\"" } else { "\"\"" };
                TilePiece::Hole(polydat::dsl::ast::TileHole {
                    expr: polydat::dsl::tile::parse_hole_expr(text, h.span)
                        .expect("a string literal"),
                    decl_type: None,
                    format: None,
                    raw: true,
                    span: h.span,
                })
            }
            TilePiece::Projection {
                source,
                sep,
                body,
                span,
            } => TilePiece::Projection {
                source: source.clone(),
                sep: sep.clone(),
                body: none_written(body, json, in_string),
                span: *span,
            },
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                span,
            } => TilePiece::Branch {
                cond: cond.clone(),
                then: none_written(then, json, in_string),
                otherwise: otherwise.as_ref().map(|o| none_written(o, json, in_string)),
                span: *span,
            },
        })
        .collect()
}

/// A hole whose wire is `None` (the module's header describes the
/// invariant). `None` when the plan's hole is not a bare read of an
/// extern with no value. Each failure starts with `tag`.
fn check_none_hole(source: &str, plan: TilePlan, sweep: bool, tag: &str) -> Option<Vec<String>> {
    use polydat::ast::Value;
    use polydat::{Engine, JitMode, Provenance};
    let (name, sentinel, shown) = match EXPRS[plan.expr] {
        UNSET => ("unset", Value::U64(SENTINEL), SENTINEL.to_string()),
        UNSET_STR => (
            "unset_s",
            Value::Str(SENTINEL_STR.into()),
            SENTINEL_STR.to_string(),
        ),
        _ => return None,
    };
    let json = ENCODINGS[plan.encoding] == Some("json");
    // A tile laid out as a JSON document, not `instring`, holds every
    // hole at a value position, where a `None` is `null`, raw or not,
    // and the rendering is a document whose hole members say so
    // themselves.
    let at_value = json && plan.layout == 1 && !plan.in_string;
    // An untyped, unformatted hole writes the sentinel as it is, so the
    // set extern shows in the tile.
    let plain = plan.ty == 0 && plan.format == 0;
    // The tile on `engine`, with the extern set to the sentinel or
    // left with no value. The outer error is a panic's text.
    let render = |engine: Engine, set: bool| -> Result<Result<String, String>, String> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut k = polydat::dsl::compile(
                source,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .map_err(|e| e.to_string())?;
            if set {
                k.set_input(name, sentinel.clone())
                    .map_err(|e| e.to_string())?;
            }
            k.put_coordinates(&[1]);
            Ok(k.pull("t").to_display_string())
        }))
        .map_err(|p| panic_text(&p))
    };
    let oracle = Engine::Interpreter(JitMode::Off);
    let mut failures = Vec::new();
    let unset = render(oracle, false);
    match &unset {
        // At a JSON value position the hole is `null`, whatever its
        // declared type and its format: the document says so itself.
        Ok(Ok(none)) if at_value => match serde_json::from_str::<serde_json::Value>(none) {
            Ok(doc) => {
                let mut holes = Vec::new();
                hole_values(&doc, &mut holes);
                if holes.is_empty() || holes.iter().any(|v| !v.is_null()) {
                    failures.push(format!(
                        "{tag}none hole: with `{name}` unset every hole at a JSON value \
                         position must be `null`; the holes read {holes:?} in {none:?}\n  \
                         source:\n{source}"
                    ));
                }
            }
            Err(e) => failures.push(format!(
                "{tag}none hole: with `{name}` unset the tile is not a JSON document: {e}: \
                 {none:?}\n  source:\n{source}"
            )),
        },
        Ok(Ok(_)) => {}
        other => failures.push(format!(
            "{tag}none hole: the tile rendered, and not with `{name}` unset on the \
             interpreter with no cones: {other:?}\n  source:\n{source}"
        )),
    }
    // Every hole writes what a `None` writes where it stands, under any
    // declared type and format, so the tile reads as the same tile with
    // each hole replaced by that text ([`none_written`]): `null` at a
    // JSON value position, and nothing inside a JSON string or under
    // another encoding. The extern set to its sentinel shows in the
    // tile where the hole writes it as it is.
    if let Ok(Ok(none)) = &unset {
        match render(oracle, true) {
            Ok(Ok(set)) => {
                // The pieces are compiled as they are: a printed body
                // read back would lose the blanks a block trims.
                let mut file = parse(source).expect("the program parsed above");
                for stmt in &mut file.statements {
                    if let Statement::Tile(t) = stmt {
                        let in_string = json && t.options.in_string;
                        t.pieces = none_written(&t.pieces, json, in_string);
                    }
                }
                let written = pp_file(&file);
                let want = std::panic::catch_unwind(|| {
                    use polydat::Kernel as _;
                    use polydat::dsl::compile::{CompileOptions, compile_interpreter_ast};
                    let mut k = compile_interpreter_ast(&file, source, &CompileOptions::default())
                        .map_err(|e| e.to_string())?;
                    k.put_coordinates(&[1]);
                    Ok::<String, String>(k.pull("t").to_display_string())
                })
                .map_err(|p| panic_text(&p));
                if plain && !set.contains(&shown) {
                    failures.push(format!(
                        "{tag}none hole: `{name}` set to {shown} does not show in the tile: \
                         {set:?}\n  source:\n{source}"
                    ));
                } else if want.as_ref().ok().and_then(|w| w.as_ref().ok()) != Some(none) {
                    failures.push(format!(
                        "{tag}none hole: with `{name}` unset the tile must read as the tile \
                         with each hole replaced by what a `None` writes there.\n  set:      \
                         {set:?}\n  expected: {want:?}\n  unset:    {none:?}\n  source:\n{source}\n  \
                         holes replaced:\n{written}"
                    ));
                }
            }
            other => failures.push(format!(
                "{tag}none hole: the tile rendered with `{name}` unset and not with it set \
                 to {shown}: {other:?}\n  source:\n{source}"
            )),
        }
    }
    // Pure native carries no `None`: it refuses the build or the read.
    if sweep
        && cfg!(feature = "jit")
        && let Ok(Ok(text)) = render(Engine::PureNative(Provenance::Auto), false)
    {
        failures.push(format!(
            "{tag}none hole: pure native rendered a tile whose hole reads `{name}`, which \
             has no value: {text:?}\n  source:\n{source}"
        ));
    }
    Some(failures)
}

/// A projection's tuples are the tuples a `for` statement over the same
/// comprehension yields (polytile.md §5.4): the comprehension
/// `COMPREHENSIONS[kind]` under [`PREAMBLE`], projected by a `json`
/// tile into one array per tuple and traversed by a `for` whose body
/// renders the same array per activation, must give the same arrays in
/// the same order, on the interpreter and, under `sweep`, on every
/// engine of [`sweep_engines`]. `None` when the `for` does not traverse
/// the comprehension at all, as it does not a generator call over a
/// per-cycle wire, which only a projection reads (§5.4); the tile must
/// then still render, and agrees with nothing. Each failure starts with
/// `tag`.
fn check_for_tuples(kind: usize, seed: u64, sweep: bool, tag: &str) -> Option<Vec<String>> {
    use polydat::{Engine, JitMode};
    let (comprehension, cells) = COMPREHENSIONS[kind];
    let comprehension = comprehension.replace("{n}", &(2 + seed % 5).to_string());
    let tile =
        format!("{PREAMBLE}tile t : json := [@for {comprehension} {{ [{cells}] }}]\n{FOLLOWING}");
    let traversal = format!(
        "{PREAMBLE}for {comprehension} {{\n  tile cell : json := [{cells}]\n}}\n{FOLLOWING}"
    );
    // `Ok(None)`: the engine declines the program, as it may any.
    let projected = |engine: Engine| -> Result<Option<String>, String> {
        std::panic::catch_unwind(|| {
            let mut k = match polydat::dsl::compile(
                &tile,
                &polydat::dsl::CompileOptions::default().engine(engine),
            ) {
                Ok(k) => k,
                Err(polydat::KernelError::Refused { .. }) => return Ok(None),
                Err(e) => return Err(e.to_string()),
            };
            k.put_coordinates(&[1]);
            Ok(Some(k.pull("t").to_display_string()))
        })
        .map_err(|p| format!("panicked: {}", panic_text(&p)))?
    };
    let traversed = |engine: Engine| -> Option<Result<String, String>> {
        std::panic::catch_unwind(|| {
            let mut k = polydat::dsl::compile(
                &traversal,
                &polydat::dsl::CompileOptions::default().engine(engine),
            )
            .ok()?;
            k.put_coordinates(&[1]);
            let index = k.traversals().len().checked_sub(1)?;
            let mut stream = k.traverse(index).ok()?;
            let mut cells = Vec::new();
            loop {
                match stream.advance() {
                    Ok(Some(mut activation)) => activation.for_each_cycle(|_, body| {
                        cells.push(body.pull("cell").to_display_string())
                    }),
                    Ok(None) => return Some(Ok(format!("[{}]", cells.join(",")))),
                    Err(e) => return Some(Err(e.to_string())),
                }
            }
        })
        .unwrap_or_else(|p| Some(Err(format!("panicked: {}", panic_text(&p)))))
    };
    let mut engines = vec![Engine::Interpreter(JitMode::Off)];
    if sweep {
        engines.extend(sweep_engines());
    }
    let mut failures = Vec::new();
    let mut compared = false;
    for engine in engines {
        let Some(want) = traversed(engine) else {
            continue;
        };
        compared = true;
        match (want, projected(engine)) {
            (_, Ok(None)) => {}
            (Ok(want), Ok(Some(got))) if want == got => {}
            // A tuple the element's slot does not take fails the
            // `for`'s activation and the tile alike.
            (Err(e), Err(t)) if t.contains("type mismatch") && e.contains("type mismatch") => {}
            (want, got) => failures.push(format!(
                "{tag}{engine}: the projection's tuples are not the `for` statement's over \
                 `{comprehension}`:\n  for:  {want:?}\n  tile: {got:?}\n  tile source:\n{tile}"
            )),
        }
    }
    compared.then_some(failures)
}

/// The planned comprehension with a `where` that reads `fznosuch`, a
/// name nothing supplies, as a bare word and as a placeholder
/// (comprehension_forms.md §5 V3): the tile's projection and a `for`
/// statement over the same text, under no pragma, each refuse it with
/// the one V3 refusal, naming it. Each failure starts with `tag`.
fn check_unknown_predicate(kind: usize, seed: u64, sweep: bool, tag: &str) -> Vec<String> {
    let (comprehension, cells) = COMPREHENSIONS[kind];
    let comprehension = comprehension.replace("{n}", &(2 + seed % 5).to_string());
    // The first element the cells read, which every tuple binds.
    let element = cells
        .trim_start_matches("${")
        .split('}')
        .next()
        .unwrap_or("k");
    // The read joins the comprehension's last `where`, or stands before
    // its `order`; no list
    // string of [`COMPREHENSIONS`] holds ` where ` after the last
    // predicate, nor ` order ` in a comprehension with no `where`.
    let mut failures = Vec::new();
    for read in ["fznosuch", "{fznosuch}"] {
        let unknown = format!("{{{element}}} > {read}");
        let filtered = if let Some(at) = comprehension.rfind(" where ") {
            format!(
                "{} where {unknown} && {}",
                &comprehension[..at],
                &comprehension[at + 7..]
            )
        } else if let Some(at) = comprehension.find(" order ") {
            format!(
                "{} where {unknown}{}",
                &comprehension[..at],
                &comprehension[at..]
            )
        } else {
            format!("{comprehension} where {unknown}")
        };
        let tile =
            format!("{PREAMBLE}tile t : json := [@for {filtered} {{ [{cells}] }}]\n{FOLLOWING}");
        let traversal = format!(
            "{PREAMBLE}for {filtered} {{\n  tile cell : json := [{cells}]\n}}\n{FOLLOWING}"
        );
        let needle = "V3: `fznosuch` read by predicate";
        failures.extend(check_refusal(&tile, needle, sweep, tag));
        failures.extend(check_refusal(&traversal, needle, sweep, tag));
    }
    failures
}

/// A program holding a refused hole is refused with the message the
/// hole earns: by the interpreter's front end, without a panic, and
/// under `sweep` by every other engine's build too. Each failure
/// starts with `tag`.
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

fn mutate(rng: &mut Rng, src: &str) -> String {
    let mut chars: Vec<char> = src.chars().collect();
    const INSERT: &[char] = &[
        '{', '}', '$', '%', '<', '>', '@', '#', '"', '\'', '(', ')', '|', ':', '!', ' ', '\n', 't',
        'i', 'l', 'e', 'f', 'o', 'r',
    ];
    for _ in 0..(1 + rng.range(4)) {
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
                let end = (at + 1 + rng.range(10)).min(chars.len());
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
    let mut rng = Rng::new(seed ^ 0x71E5_71E5);
    for i in 0..iterations {
        if failures.len() >= MAX {
            failures.push(format!("[seed {seed:#x}] … stopping after {MAX} failures"));
            break;
        }
        let mut g = Gen::new(rng.next_u64());
        let (clean, _) = g.program();
        let source = mutate(&mut rng, &clean);
        let tag = format!("[seed {seed:#x}] iteration {}: ", i);
        let repro = format!(
            "reproduce: FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test -p polydat --test suite fuzz_tile_syntax::mutated",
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
    let outcome = std::panic::catch_unwind(|| {
        let parsed = parse(source)?;
        let printed = pp_file(&parsed);
        parse(&printed).map_err(|e| {
            format!("printed form of a parsed mutant does not parse: {e}\n  printed:\n{printed}")
        })?;
        polydat::dsl::compile(source, &polydat::dsl::CompileOptions::default())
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
        Ok(Ok(_)) => {}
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
fn wellformed_tiles_parse_print_and_are_declined() {
    let seed = env_u64("FUZZ_SEED", 0x7113_5EED);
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
fn mutated_tiles_never_panic() {
    let seed = env_u64("FUZZ_SEED", 0x7113_5EED);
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
    let mut rng = Rng::new(11);
    let (
        mut holes,
        mut typed,
        mut formatted,
        mut raw,
        mut projections,
        mut branches,
        mut custom,
        mut heredoc,
        mut block,
        mut escapes,
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    for _ in 0..200 {
        let mut g = Gen::new(rng.next_u64());
        let (src, shapes) = g.program();
        fn walk(
            shapes: &[Shape],
            holes: &mut i32,
            typed: &mut i32,
            formatted: &mut i32,
            raw: &mut i32,
            projections: &mut i32,
            branches: &mut i32,
        ) {
            for s in shapes {
                match s {
                    Shape::Static => {}
                    Shape::Hole {
                        typed: t,
                        formatted: f,
                        raw: r,
                    } => {
                        *holes += 1;
                        if *t {
                            *typed += 1
                        };
                        if *f {
                            *formatted += 1
                        };
                        if *r {
                            *raw += 1
                        }
                    }
                    Shape::Projection { body, .. } => {
                        *projections += 1;
                        walk(body, holes, typed, formatted, raw, projections, branches)
                    }
                    Shape::Branch {
                        then, otherwise, ..
                    } => {
                        *branches += 1;
                        walk(then, holes, typed, formatted, raw, projections, branches);
                        walk(
                            otherwise,
                            holes,
                            typed,
                            formatted,
                            raw,
                            projections,
                            branches,
                        )
                    }
                }
            }
        }
        walk(
            &shapes,
            &mut holes,
            &mut typed,
            &mut formatted,
            &mut raw,
            &mut projections,
            &mut branches,
        );
        if src.contains("delims") || src.contains("sigil") {
            custom += 1;
        }
        if src.contains("<<<") {
            heredoc += 1;
        }
        if src.contains(":= {") {
            block += 1;
        }
        if src.contains(&format!("{}{}lit ", g.opts.open, g.opts.open)) {
            escapes += 1;
        }
    }
    assert!(
        holes > 100
            && typed > 20
            && formatted > 20
            && raw > 10
            && projections > 20
            && branches > 20
            && custom > 50
            && heredoc > 20
            && block > 10
            && escapes > 5,
        "generator coverage too thin: holes={holes} typed={typed} formatted={formatted} raw={raw} projections={projections} branches={branches} custom={custom} heredoc={heredoc} block={block} escapes={escapes}"
    );
}

/// The dimensions of [`TilePlan`], in the order [`plan_of`] reads them.
fn tile_dimensions() -> Vec<(&'static str, usize)> {
    vec![
        ("delims", DELIMS.len()),
        ("sigil", SIGILS.len()),
        ("strict", 2),
        ("instring", 2),
        ("encoding", ENCODINGS.len()),
        ("body_form", BODY_FORMS.len()),
        ("depth", MAX_DEPTH + 1),
        ("directive", DIRECTIVES.len()),
        ("comprehension", COMPREHENSIONS.len()),
        ("sep", 2),
        ("else", 2),
        ("expr", EXPRS.len()),
        ("type", TYPES.len() + 1),
        ("format", FORMATS.len() + 1),
        ("raw", 2),
        ("word", STATIC_WORDS.len()),
        ("escape", 2),
        ("layout", LAYOUTS.len()),
        ("refusal", REFUSALS.len() + 1),
    ]
}

fn plan_of(v: &[usize]) -> TilePlan {
    TilePlan {
        delims: v[0],
        sigil: v[1],
        strict: v[2] == 1,
        in_string: v[3] == 1,
        encoding: v[4],
        body_form: v[5],
        depth: v[6],
        directive: v[7],
        comprehension: v[8],
        sep: v[9] == 1,
        has_else: v[10] == 1,
        expr: v[11],
        ty: v[12],
        format: v[13],
        raw: v[14] == 1,
        word: v[15],
        escape: v[16] == 1,
        layout: v[17],
        refusal: v[18],
    }
}

/// Whether `shapes` hold a projection, and whether a branch.
fn directives_in(shapes: &[Shape]) -> (bool, bool) {
    shapes.iter().fold((false, false), |(p, b), s| match s {
        Shape::Projection { body, .. } => {
            let (_, inner) = directives_in(body);
            (true, b || inner)
        }
        Shape::Branch {
            then, otherwise, ..
        } => {
            let (in_then, _) = directives_in(then);
            let (in_else, _) = directives_in(otherwise);
            (p || in_then || in_else, true)
        }
        _ => (p, b),
    })
}

/// The dimensions of [`tile_dimensions`] the tile of `plan` whose
/// generated shapes are `expected` has no construct for: `directive`
/// (7) at depth 0, `comprehension` (8) and `sep` (9) without a
/// projection, `else` (10) without a branch, and a JSON `layout` (17)
/// under another encoding.
fn idle_of(plan: TilePlan, expected: &[Shape]) -> Vec<usize> {
    let (projection, branch) = directives_in(expected);
    let mut idle = Vec::new();
    if plan.depth == 0 {
        idle.push(7);
    }
    if !projection {
        idle.extend([8, 9]);
    }
    if !branch {
        idle.push(10);
    }
    if plan.layout > 0 && !plan.json_layout() {
        idle.push(17);
    }
    idle
}

/// Every check of one planned combination under `seed`: the
/// well-formed invariants, the `None` hole, and the combination's
/// refusal.
fn check_planned(plan: TilePlan, seed: u64, sweep: bool) -> Checked {
    let (source, expected) = Gen::planned(seed, plan).program();
    let tag = format!("seed {seed:#x}: ");
    let mut checked = check_wellformed(&source, &expected, sweep, &tag, "");
    // `FUZZ_TRACE` shows each planned program and whether it rendered.
    if std::env::var_os("FUZZ_TRACE").is_some() {
        eprintln!(
            "fuzz_tile_syntax: {plan:?}\n{source}  -> {:?}",
            checked.rendered
        );
    }
    checked.idle = idle_of(plan, &expected);
    let (projection, _) = directives_in(&expected);
    // Every wire the program declares is a wire of the tile's scope,
    // which a hole sees wherever it stands (polytile.md §5.3, §5.4),
    // so the compiler never calls one unknown.
    if let Err(e) = &checked.rendered {
        for wire in DECLARED {
            if e.contains(&format!("unknown wire: '{wire}'")) {
                // One line: the combination names the program, and
                // `FUZZ_TRACE` prints it.
                checked.failures.push(format!(
                    "{tag}the program declares `{wire}` in the tile's scope and the compiler \
                     calls it unknown: {}",
                    e.lines().next().unwrap_or_default()
                ));
            }
        }
        return checked;
    }
    if let Some(failures) = check_none_hole(&source, plan, sweep, &tag) {
        checked.failures.extend(failures);
        checked
            .checks
            .push("none hole: the tile with the extern unset and set");
    }
    if projection && let Some(failures) = check_for_tuples(plan.comprehension, seed, sweep, &tag) {
        checked.failures.extend(failures);
        checked
            .checks
            .push("for tuples: the projection's tuples are the `for` statement's");
    }
    if projection {
        checked.failures.extend(check_unknown_predicate(
            plan.comprehension,
            seed,
            sweep,
            &tag,
        ));
        checked.checks.push(
            "unknown predicate name: refused by the tile, and by a `for` over the same text, under no pragma",
        );
    }
    // The refused hole, or the refused tile, goes into a program that
    // otherwise renders, so the refusal is its own.
    if plan.refusal > 0 {
        let refused = Gen::refused_program(seed, plan);
        let needle = REFUSALS[plan.refusal - 1].2;
        checked
            .failures
            .extend(check_refusal(&refused, needle, sweep, &tag));
        checked
            .checks
            .push("refusal: the hole refused by its message");
    }
    checked
}

/// Every engine in every provenance mode, the interpreter with its
/// cones off, automatic and forced.
fn every_engine() -> Vec<polydat::Engine> {
    use polydat::{Engine, JitMode, Provenance};
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Closures(mode));
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// The truth sweep over one condition of [`CONDITIONS`]: a tile branch
/// on it, and `if(cond, 1, 0)`, `cond && 1` and `cond || 0` in holes of
/// the same tile, over [`PREAMBLE`], beside a `for` statement whose
/// `where` predicate reads it from the scope, on every engine in every
/// provenance mode at cycles 0 to 2. Each must read the value by the
/// one truth rule (polydat_grammar.md §7.2): it writes the branch's `1`
/// or `0`, and the `for` keeps its one tuple exactly when the branch is
/// true. For a `None` condition, which the branch reads as false, the
/// holes write nothing, since `if`, `&&` and `||` are `None` (Rule 1),
/// and the predicate keeps no tuple. A condition of
/// [`TRUE_CONDITIONS`] is true on every cycle, and every other but the
/// comparison false.
fn truth_sweep_failures(cond: &str) -> Vec<String> {
    use polydat::KernelError;
    let predicate = if cond == "x > 1" {
        "{x} > 1".to_string()
    } else {
        format!("{{{cond}}}")
    };
    // `!` negates the truth of every kind but an integer, whose `!` is
    // bitwise (polydat_grammar.md §6.3): an integer's negated truth is
    // that of its `||`, a `bool`.
    let negated = if ["cond_zu", "cond_u", "cond_zi", "cond_i", "unset"].contains(&cond) {
        format!("!({cond} || 0)")
    } else {
        format!("!({cond})")
    };
    let source = format!(
        "{PREAMBLE}tv_if := if({cond}, 1, 0)\n\
         tv_and := {cond} && 1\n\
         tv_or := {cond} || 0\n\
         tv_not := {negated}\n\
         tile t := \"@if {cond} {{1}} @else {{0}}|${{tv_if}}|${{tv_and}}|${{tv_or}}|${{tv_not}}\"\n\
         for k in 1..2 where {predicate} {{\n  kept := k\n}}\n{FOLLOWING}"
    );
    let mut failures = Vec::new();
    for engine in every_engine() {
        let mut k = match polydat::dsl::compile(
            &source,
            &polydat::dsl::CompileOptions::default().engine(engine),
        ) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => {
                failures.push(format!("`{cond}` on {engine}: compile: {e}\n{source}"));
                continue;
            }
        };
        for cycle in 0..3u64 {
            let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                k.put_coordinates(&[cycle]);
                let tile = k.pull("t").to_display_string();
                let index = k.traversals().len() - 1;
                let mut stream = k.traverse(index).expect("the `for` opens");
                let mut kept = 0;
                while let Some(mut activation) = stream.advance().expect("the `for` advances") {
                    activation.for_each_cycle(|_, _| kept += 1);
                }
                format!("{tile}|{}", "1".repeat(kept))
            }));
            let got = match rendered {
                Ok(got) => got,
                // Pure native carries no `None` and refuses its read of
                // the unset extern.
                Err(p)
                    if matches!(engine, polydat::Engine::PureNative(_))
                        && cond.contains("unset")
                        && panic_text(&p).contains("cannot carry a `None`") =>
                {
                    continue;
                }
                Err(p) => {
                    failures.push(format!(
                        "`{cond}` on {engine} at cycle {cycle} panicked: {}",
                        panic_text(&p)
                    ));
                    continue;
                }
            };
            let branch = got.split('|').next().unwrap_or_default();
            let want = match (cond, branch) {
                ("unset", _) => "0|||||".to_string(),
                (_, "1") => "1|1|true|true|false|1".to_string(),
                _ => "0|0|false|false|true|".to_string(),
            };
            let truth = match cond {
                "x > 1" => None,
                "unset" => Some(false),
                c => Some(TRUE_CONDITIONS.contains(&c)),
            };
            if got != want || truth.is_some_and(|t| (branch == "1") != t) {
                failures.push(format!(
                    "`{cond}` on {engine} at cycle {cycle}: the tile, `if`, `&&`, `||`, `!` \
                     and `where` read {got:?}, where the one truth rule reads {want:?}{}",
                    truth.map_or(String::new(), |t| format!(
                        " with the branch {}",
                        u8::from(t)
                    ))
                ));
            }
        }
    }
    failures
}

/// The truth sweep (polydat_grammar.md §7.2) over every condition a
/// branch draws, so the generator's conditions hold a tile branch,
/// `if(…)`, `&&`, `||`, `!` and a `where` predicate to one rule.
#[test]
fn every_condition_reads_by_one_truth_rule_on_every_surface() {
    let mut failures = Vec::new();
    for cond in CONDITIONS {
        failures.extend(truth_sweep_failures(cond));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn every_comprehension_projects_the_tuples_a_for_yields() {
    // Each comprehension of the `comprehension` dimension, on every
    // engine, whatever the planned combinations draw. Those whose
    // clauses read wires of the scope must be compared: the `for`
    // traverses them.
    let mut failures = Vec::new();
    for (kind, (comprehension, _)) in COMPREHENSIONS.iter().enumerate() {
        match check_for_tuples(kind, kind as u64, true, &format!("`{comprehension}`: ")) {
            Some(found) => failures.extend(found),
            None if [" in a", " in b"].iter().any(|w| comprehension.contains(w)) => {
                failures.push(format!(
                    "`{comprehension}`: the `for` did not traverse it, so nothing was compared"
                ))
            }
            None => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn every_planned_form_parses_and_matches() {
    // One program per value of each dimension, through the parse and
    // shape invariants, so a plan the generator cannot honour fails
    // here rather than only in the manual superfuzz.
    let dims = tile_dimensions();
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
fn every_refusal_and_none_hole_is_checked_in_a_tile_that_renders() {
    // Each refused hole, and each extern with no value in each layout
    // and encoding, in a plain tile that is known to render, so these
    // are checked whatever the planned combinations around them do.
    let plain = TilePlan {
        delims: 0,
        sigil: 0,
        strict: false,
        in_string: false,
        encoding: 0,
        body_form: 1,
        depth: 1,
        directive: 0,
        comprehension: 0,
        sep: false,
        has_else: false,
        expr: 0,
        ty: 0,
        format: 0,
        raw: false,
        word: 0,
        escape: false,
        layout: 0,
        refusal: 0,
    };
    let mut failures = Vec::new();
    let mut run = |plan: TilePlan, seed: u64, wants: &str| {
        let checked = check_planned(plan, seed, false);
        let tag = format!("{plan:?}: ");
        if !checked.checks.iter().any(|c| c.starts_with(wants)) {
            failures.push(format!(
                "{tag}the plain tile did not render, so no {wants} check was made"
            ));
        }
        failures.extend(checked.failures.into_iter().map(|f| format!("{tag}{f}")));
    };
    for refusal in 1..=REFUSALS.len() {
        let plan = TilePlan {
            refusal,
            depth: refusal % (MAX_DEPTH + 1),
            ..plain
        };
        run(plan, refusal as u64, "refusal");
    }
    let unset = |expr: &str| EXPRS.iter().position(|e| *e == expr).expect("in EXPRS");
    for expr in [unset(UNSET), unset(UNSET_STR)] {
        for encoding in 0..ENCODINGS.len() {
            for layout in 1..LAYOUTS.len() {
                for depth in 0..=MAX_DEPTH {
                    let plan = TilePlan {
                        expr,
                        encoding,
                        layout,
                        depth,
                        directive: depth % DIRECTIVES.len(),
                        has_else: true,
                        ..plain
                    };
                    run(
                        plan,
                        (expr * 31 + encoding * 7 + layout) as u64,
                        "none hole",
                    );
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

/// Whether a hole reading `expr` takes the declared type `ty`
/// (polytile.md §4.1): a declared `bool` reads the value's truth, of
/// any type, and any other declared type takes the wire's type where
/// the catalog converts the one to the other inside a graph, in class
/// A (`auto_adapter`, type_system.md §3); a narrowing and a parse of
/// text (class B) are written out in the expression. So a string takes
/// no number and no `json`, a number no narrower or other-signed
/// integer, and an `f64` no `json`, whose JSON has no non-finite number
/// (type_system.md §3.4).
fn hole_converts(expr: &str, ty: &str) -> bool {
    let wire = if expr == UNSET_STR || expr.starts_with('"') {
        "str"
    } else if expr.starts_with("to_i64") {
        "i64"
    } else if expr.starts_with("sum_of") {
        "f64"
    } else {
        "u64"
    };
    let port = |t: &str| polydat::ast::PortType::from_keyword(t).expect("a type keyword");
    ty == "bool"
        || wire == ty
        || polydat::compile::assembly::auto_adapter(port(wire), port(ty)).is_some()
}

/// The superfuzz's space: [`tile_dimensions`] with their values named,
/// and the tile's idle dimensions under base seed `base` as its
/// predictor. The groups covered three ways are the ones the
/// generator's comments name as meeting in one piece of text: the
/// encoding, the layout and the hole's expression (where a hole stands
/// in a JSON document decides what a `None` writes, polytile.md §4.3),
/// and the delimiters, the escape and the body form (a block body must
/// balance, so the escape is kept out of one whose delimiter holds a
/// bracket).
fn tile_space(base: u64) -> super::common::superfuzz::Space {
    use super::common::superfuzz::{Space, seed_for};
    let optional = |names: &[&str]| {
        std::iter::once("none".to_string())
            .chain(names.iter().map(|n| n.to_string()))
            .collect::<Vec<_>>()
    };
    let at = |name: &str| {
        tile_dimensions()
            .iter()
            .position(|d| d.0 == name)
            .expect("a dimension of the tile superfuzz")
    };
    let (depth, directive, comprehension, sep, has_else, encoding, layout) = (
        at("depth"),
        at("directive"),
        at("comprehension"),
        at("sep"),
        at("else"),
        at("encoding"),
        at("layout"),
    );
    let (strict, expr, ty) = (at("strict"), at("expr"), at("type"));
    Space::new("superfuzz_tile_syntax", &tile_dimensions())
        .seeded(base)
        .forbid(move |p| {
            let (e, t) = p.of(expr, ty)?;
            (t > 0 && !hole_converts(EXPRS[e], TYPES[t - 1])).then_some(
                "the hole's wire has no conversion to the declared type, so the tile is refused",
            )
        })
        .forbid(move |p| {
            (p.of(strict, ty) == Some((1, 1 + TYPES.iter().position(|t| *t == "json")?))).then_some(
                "strict mode refuses every implicit adapter a declaration needs \
                     (polytile.md §4.4), and no hole expression's wire is json",
            )
        })
        .names("delims", DELIMS.iter().map(|(o, c)| format!("{o} {c}")))
        .names("sigil", SIGILS)
        .names("encoding", ENCODINGS.iter().map(|e| e.unwrap_or("none")))
        .names("body_form", BODY_FORMS)
        .names("directive", DIRECTIVES)
        .names("comprehension", COMPREHENSIONS.iter().map(|c| c.0))
        .names("expr", EXPRS)
        .names("type", optional(TYPES))
        .names("format", optional(FORMATS))
        .names("word", STATIC_WORDS)
        .names("layout", LAYOUTS)
        .names(
            "refusal",
            std::iter::once("none").chain(REFUSALS.iter().map(|r| r.1.trim_end())),
        )
        .exclude(move |p| match p.of(encoding, layout) {
            Some((e, l)) if l > 0 && ENCODINGS[e] != Some("json") => {
                Some("a JSON layout applies only under the json encoding")
            }
            _ => None,
        })
        .exclude(move |p| {
            (p.get(depth) == Some(0)
                && [directive, comprehension, sep, has_else]
                    .iter()
                    .any(|&d| p.get(d).is_some()))
            .then_some("a tile of depth 0 holds no directive")
        })
        .exclude(move |p| {
            (p.get(directive) == Some(1)
                && (p.get(comprehension).is_some() || p.get(sep).is_some()))
            .then_some("a comprehension and a separator belong to a projection, not a branch")
        })
        .exclude(move |p| {
            (p.get(has_else).is_some()
                && (p.get(directive) == Some(0)
                    || p.get(comprehension).is_some()
                    || p.get(sep).is_some()))
            .then_some("an else belongs to a branch, and the nesting directive is one or the other")
        })
        .interacting(&["encoding", "layout", "expr"])
        .interacting(&["delims", "escape", "body_form"])
        .predict(move |v, key| {
            let plan = plan_of(v);
            let (_, expected) = Gen::planned(seed_for(base, key, 0), plan).program();
            idle_of(plan, &expected)
        })
}

/// MANUAL — every dimension of the generator, by design: the covering
/// set of `common::superfuzz` (every pair, the interacting triples, and
/// the neighbours of each sole cover), or with `SUPERFUZZ_MODE=deep`
/// that set and random combinations after it:
///
/// ```text
/// cargo nextest run -p polydat --run-ignored only -E 'test(/superfuzz_tile_syntax/)' --no-capture
/// ```
#[test]
#[ignore = "manual superfuzz — the covering set by default; run with `--run-ignored only`"]
fn superfuzz_tile_syntax() {
    use super::common::superfuzz;
    let base = env_u64("FUZZ_SEED", 0x7113_5EED);
    let seeds = superfuzz::seeds_per_combination();
    // Every combination sweeps the engines unless `FUZZ_ENGINE_SWEEP`
    // sets a stride over combinations; 0 turns the sweep off.
    let stride = env_u64("FUZZ_ENGINE_SWEEP", 1);
    superfuzz::cover(tile_space(base), |c| {
        let plan = plan_of(&c.values);
        let sweep = stride != 0 && c.index % stride == 0;
        let mut outcome = superfuzz::Outcome::default();
        for k in 0..seeds {
            let seed = superfuzz::seed_for(base, c.key, k);
            let checked = check_planned(plan, seed, sweep);
            outcome.effective |= checked.rendered.is_ok();
            outcome.idle = checked.idle;
            outcome.violations.extend(checked.failures);
            outcome.checks.extend(checked.checks);
            let (source, _) = Gen::planned(seed, plan).program();
            let mutant = mutate(&mut Rng::new(seed ^ 0x71E5_71E5), &source);
            let tag = format!("seed {seed:#x} mutant: ");
            outcome.violations.extend(check_mutant(&mutant, &tag, ""));
        }
        outcome
    });
}

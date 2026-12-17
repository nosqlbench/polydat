// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Validation — comprehension_forms.md §5 (V1-V9) and §5.8 (modes).
//!
//! [`validate`] is the single entry point. Walking the AST
//! bottom-up, every variant's V-axiom checks fire; any failure
//! produces a typed [`ValidationError`]. Degenerate-but-defined
//! compositions emit a [`ValidationWarning`] in Permissive mode
//! and become hard errors in Strict mode. The compile stage
//! (`CompiledComprehension::from_ast` and the `for` lowering) runs it
//! on the tree as written, before any rewrite, so acceptance is a
//! property of the source text, and every rewrite keeps an accepted
//! tree accepted.
//!
//! What [`validate`] returns is the proof: a [`Validated`] holds the
//! tree it accepted, and nothing else constructs one. The evaluators
//! ([`crate::iteration::comprehension::runtime`]) and the IR compiler
//! ([`crate::iteration::comprehension::ir::compile()`]) take a
//! `Validated`, so a tree no validation accepted cannot reach either
//! (comprehension_forms.md §9.6).
//!
//! V4 (per-strategy input-shape contract) fires at two times
//! (comprehension_forms.md §10.7.8):
//!
//! 1. **Compile time** — this module, against the AST's static
//!    metadata-derived [`IndexFn`]. For
//!    [`crate::iteration::comprehension::eval_source::EvalClass::Static`]
//!    sources the static IndexFn equals the runtime IndexFn, so a
//!    tree accepted here is never refused at a strategy. A
//!    `ContextRequired` source (a Generator that references a name, a
//!    WorkloadParamList) is judged by what its text declares: its
//!    `cardinality_hint`, or an unknown count.
//! 2. **Strategy invocation** — the runtime evaluator
//!    ([`crate::iteration::comprehension::runtime::evaluate_indexed`])
//!    calls
//!    [`crate::iteration::comprehension::strategies::Strategy::accepts_input`]
//!    against the evaluated input's `index_fn`. For a context-required
//!    source this is the authoritative check.

use serde::{Deserialize, Serialize};

use super::ast::Comprehension;
use super::cardinality::CardinalityClass;
use super::metadata::{IndexFn, Metadata};
use super::source::Source;
use super::strategy::{StrategyName, ZipMode};

/// Validation mode (comprehension_forms.md §5.8).
///
/// `Permissive` (default) enforces V1-V9 as errors and surfaces
/// degenerate-composition warnings non-blockingly. `Strict`
/// promotes those warnings to errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Mode {
    #[default]
    /// V1 through V9 are errors; degenerate compositions are warnings.
    Permissive,
    /// Degenerate compositions are errors too.
    Strict,
}

/// Result of a validation pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationReport {
    /// The warnings the pass raised.
    pub warnings: Vec<ValidationWarning>,
}

/// A comprehension [`validate`] accepted, with the report of that
/// validation (comprehension_forms.md §5, §9.6).
///
/// This is the proof the evaluators and the IR compiler ask for. Its
/// fields are private and it does not deserialize, so the only ways to
/// hold one are [`validate`], which checks V1, V2 and V4 to V9 on the
/// tree as written, and [`Validated::optimized`], which applies the §10
/// rewrites to an accepted tree, each of which keeps an accepted tree
/// accepted (§10.6). A tree that crosses a serialization boundary, or
/// that is rewritten by anything else, is validated again on the far
/// side.
///
/// It dereferences to the [`Comprehension`] it holds, so every reading
/// of a tree (its metadata, its names, its text) reads a validated one
/// directly.
#[derive(Debug, Clone, PartialEq)]
pub struct Validated {
    tree: Comprehension,
    report: ValidationReport,
}

impl Validated {
    /// The accepted tree.
    pub fn tree(&self) -> &Comprehension {
        &self.tree
    }

    /// The accepted tree, giving up the proof.
    pub fn into_tree(self) -> Comprehension {
        self.tree
    }

    /// What the validation reported: the degenerate compositions it
    /// accepted as warnings (§5.8).
    pub fn report(&self) -> &ValidationReport {
        &self.report
    }

    /// The warnings of [`Self::report`].
    pub fn warnings(&self) -> &[ValidationWarning] {
        &self.report.warnings
    }

    /// The tree after the §10 rewrites
    /// ([`optimize`](crate::iteration::comprehension::optimize::optimize)),
    /// still validated: the optimizer's contract (§10.6) is that each
    /// rewrite yields the tuples of the tree it rewrites, and an
    /// accepted tree stays accepted. The report is the one the tree as
    /// written earned.
    pub fn optimized(&self) -> Validated {
        Validated {
            tree: crate::iteration::comprehension::optimize::optimize(self.tree.clone()),
            report: self.report.clone(),
        }
    }
}

impl std::ops::Deref for Validated {
    type Target = Comprehension;

    fn deref(&self) -> &Comprehension {
        &self.tree
    }
}

impl AsRef<Comprehension> for Validated {
    fn as_ref(&self) -> &Comprehension {
        &self.tree
    }
}

/// V-axiom violation. Each variant carries enough context to
/// produce a useful diagnostic at the call site.
#[derive(Debug, Clone, PartialEq)]
pub enum ValidationError {
    /// V1 — cartesian or zip children share a name.
    V1DuplicateName {
        /// The combinator whose children share the name.
        combinator: &'static str,
        /// The duplicated name.
        name: String,
    },

    /// V2 — union children disagree on tuple shape.
    V2ShapeMismatch {
        /// The tuple shape of the first child.
        expected: Vec<String>,
        /// The shape that differs.
        actual: Vec<String>,
    },

    /// V3 — a clause source or a filter predicate reads a name that
    /// neither the comprehension binds where it is read nor the surface
    /// it is evaluated on supplies ([`check_names`]).
    V3UnresolvedNames {
        /// Each such name, with where it is read, in tree order.
        reads: Vec<NameRead>,
    },

    /// V4 — strategy applied to an input whose metadata-derived
    /// [`IndexFn`] it cannot accept (per-strategy table in
    /// `check_strategy_input_shape`). A strategy that selects from
    /// the shape reads through the untruncated orders under it, and
    /// V5 looks through one filter layer; nested filters are
    /// rejected.
    V4InputShape {
        /// The strategy applied.
        strategy: StrategyName,
        /// Why its input's shape is unacceptable.
        reason: String,
    },

    /// V6 — non-Lex order applied to an `Unbounded` discrete input,
    /// one whose count the build does not know. A zip takes such a
    /// child in every mode, counting it when the traversal opens.
    V6UnboundedDiscrete {
        /// The operator applied.
        operator: &'static str,
        /// The unbounded input's cardinality class.
        cardinality: CardinalityClass,
    },

    /// V7 — zip cardinality contract violated. Three sub-cases:
    /// Strict-mode mismatch, mixed-class children, or any
    /// continuous child.
    V7ZipCardinality {
        /// The zip mode in force.
        mode: ZipMode,
        /// Which contract was violated.
        reason: String,
    },

    /// V8 — continuous source requires explicit sampling OR
    /// source declares a non-integrable measure.
    V8ContinuousRequirement {
        /// What the source lacks.
        reason: String,
    },

    /// V9 — union children include a continuous or mixed-class
    /// child.
    V9UnionClassMismatch {
        /// Which child mismatches, and how.
        reason: String,
    },

    /// Strict mode (comprehension_forms.md §5.8): a degenerate composition the
    /// permissive mode only warns about.
    StrictWarning(ValidationWarning),
    /// A source that needs a scope, on the scope-less surfaces
    /// (comprehension_forms.md §9.5.2, §10.7.0): a coordinate stream
    /// binds no names, the traversal does.
    ContextRequired {
        /// The clause.
        name: String,
        /// The names its source references.
        references: Vec<String>,
    },
    /// A filter whose predicate names what its tuples do not bind, on
    /// the scope-less surfaces: a traversal resolves such a name in
    /// the scope it opens in, and a coordinate stream has none.
    PredicateContextRequired {
        /// The predicate.
        predicate: String,
        /// The names it references that its tuples do not bind.
        references: Vec<String>,
    },
    /// A context-free source that could not be evaluated, on the
    /// scope-less surfaces. Its only evaluation is the compile's, in
    /// the empty scope, so its failure is the comprehension's error
    /// rather than a clause that dispenses nothing.
    SourceFailed {
        /// The clause.
        name: String,
        /// The evaluator's message.
        message: String,
    },
    /// A `where` predicate that is neither a predicate of the
    /// predicate grammar nor, its placeholders read as values, an
    /// expression of the language (comprehension_forms.md §3.2): it has
    /// no meaning whatever its names are bound to, so it is refused when
    /// the comprehension is built rather than each time it is evaluated.
    PredicateSyntax {
        /// The predicate as written.
        predicate: String,
        /// The expression parser's refusal of it.
        reason: String,
    },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::V1DuplicateName { combinator, name } => {
                write!(
                    f,
                    "V1: `{combinator}` binds the name `{name}` more than once"
                )
            }
            Self::V2ShapeMismatch { expected, actual } => write!(
                f,
                "V2: tuple shape ({}) does not match ({})",
                actual.join(", "),
                expected.join(", ")
            ),
            Self::V3UnresolvedNames { reads } => write_unresolved(f, reads),
            Self::V4InputShape { strategy, reason } => {
                write!(
                    f,
                    "V4: strategy `{strategy:?}` cannot take this input: {reason}"
                )
            }
            Self::V6UnboundedDiscrete {
                operator,
                cardinality,
            } => write!(
                f,
                "V6: `{operator}` cannot materialize a {cardinality:?} stream"
            ),
            Self::V7ZipCardinality { mode, reason } => {
                write!(f, "V7: zip in {mode:?} mode: {reason}")
            }
            Self::V8ContinuousRequirement { reason } => {
                write!(f, "V8: continuous source: {reason}")
            }
            Self::StrictWarning(w) => write!(f, "strict mode: {w}"),
            Self::ContextRequired { name, references } => write!(
                f,
                "clause '{name}' needs a scope to bind {}; a coordinate stream has none: \
                 traverse it with `for`, which captures those names when it opens",
                references.join(", ")
            ),
            Self::PredicateContextRequired {
                predicate,
                references,
            } => write!(
                f,
                "predicate '{predicate}' needs a scope to bind {}; a coordinate stream has none: \
                 traverse it with `for`, which captures those names when it opens",
                references.join(", ")
            ),
            Self::V9UnionClassMismatch { reason } => {
                write!(f, "V9: union children differ in class: {reason}")
            }
            Self::SourceFailed { name, message } => {
                write!(f, "clause '{name}' cannot be evaluated: {message}")
            }
            Self::PredicateSyntax { predicate, reason } => {
                write!(f, "the predicate `{predicate}` is no expression: {reason}")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// The V3 refusal over `reads` (comprehension_forms.md §5 V3): each name
/// with where it is read, the known name nearest each where there is one
/// ([`NameRead::nearest`]), written as the place it is read in reads a
/// name (`{k}` in a predicate), and for a bare word in a predicate, how
/// a string and a scope's name are written.
fn write_unresolved(f: &mut std::fmt::Formatter<'_>, reads: &[NameRead]) -> std::fmt::Result {
    // `all(<cursor>)` reads the cursor's two extent outputs; each names
    // the cursor, once.
    let mut each: Vec<String> = reads
        .iter()
        .map(
            |r| match polydat_grammar::comprehension::source::cursor_of_extent_name(&r.name) {
                Some(cursor) => format!("the extent of cursor `{cursor}` read by {}", r.site),
                None => format!("`{}` read by {}", r.name, r.site),
            },
        )
        .collect();
    each.dedup();
    write!(
        f,
        "V3: {} {} bound neither by the comprehension nor by the scope it is evaluated in",
        each.join(", "),
        if each.len() == 1 { "is" } else { "are" }
    )?;
    let mut nearest: Vec<String> = Vec::new();
    for r in reads {
        let Some(near) = &r.nearest else { continue };
        // A record's member is held under `r__m` and written `r.m`; a
        // name the compiler made (`__…`) is no name to suggest.
        let Some(near) = crate::kernel::wire_as_written(near) else {
            continue;
        };
        let written = match r.site {
            ReadSite::Predicate { .. } => format!("`{{{near}}}`"),
            ReadSite::Source { .. } => format!("`{near}`"),
        };
        let line = if reads.len() == 1 {
            written
        } else {
            format!("{written} for `{}`", r.name)
        };
        if !nearest.contains(&line) {
            nearest.push(line);
        }
    }
    if !nearest.is_empty() {
        write!(f, "; did you mean {}?", nearest.join(", "))?;
    }
    if let Some(bare) = reads.iter().find(|r| r.bare) {
        write!(
            f,
            "; a bare word in a predicate is a name, which nothing supplies: a string in a \
             predicate is quoted, as in `\"{}\"`, and a scope's name is read as `{{{}}}`",
            bare.name, bare.name
        )?;
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Non-blocking warning for degenerate-but-defined compositions
/// (comprehension_forms.md §5.8).
pub enum ValidationWarning {
    /// Lattice-geometric strategy (`Extrema` / `Shells` /
    /// `Diagonal` / `Antidiagonal`) over a 1-axis input.
    /// Collapses to {first, last} or a trivial walk; usually
    /// not what the author meant.
    DegenerateGeometric {
        /// The strategy applied.
        strategy: StrategyName,
    },

    /// `Lhs` over a 1-axis input. Equivalent to `Shuffle`;
    /// two names for one behavior.
    LhsDegenerate,

    /// `filter(c, "true")`. Empty-effect filter — usually a
    /// bug-shaped predicate. The optimizer's R0a elides it.
    TriviallyTrueFilter,

    /// `filter(c, "false")`. Empty dispense sequence. If
    /// intentional, use an empty literal source; otherwise the
    /// predicate is bug-shaped.
    TriviallyFalseFilter,

    /// A clause whose source is *provably* empty: its cardinality
    /// is `Bounded(0)` (`x in []`, `x in 5..5`, a context-free
    /// generator the compile evaluated to nothing). The clause is
    /// well-formed and an empty stream is a legal value, so this
    /// is degenerate rather than wrong — but it empties every
    /// cartesian it takes part in, so a whole traversal dispenses
    /// nothing and usually that is a typo in the source.
    ///
    /// A source whose count is not known at construction (an
    /// interpolated call, a parameter without a length) is
    /// `Unbounded`, never `Bounded(0)`, so it cannot reach here:
    /// emptiness it discovers at evaluation is reported by the
    /// per-clause yields instead ([`super::runtime::ClauseYield`]).
    EmptySource {
        /// The clause's element name.
        var: String,
        /// The source's canonical text, when it has one.
        source: Option<String>,
        /// Why it is empty, when the validation or the build can say:
        /// an integer range's start and end, and its step when that
        /// walks away from the end (`it starts at 5, which is not below
        /// its end 5`), and, for a range the build computed, a bound
        /// that wrapped. `None` for a source it cannot say it of.
        reason: Option<String>,
    },

    /// Singleton variant of a combinator: `zip([c], _)`,
    /// `cartesian(c)`, `union(c)`. Identity per
    /// comprehension_forms.md §4.2 I1-I3; the optimizer's R0a
    /// elides it.
    SingletonCombinator {
        /// The combinator with one child.
        combinator: &'static str,
    },
}

impl std::fmt::Display for ValidationWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DegenerateGeometric { strategy } => write!(
                f,
                "`{strategy:?}` over a one-axis input collapses to its ends; use `Lex` with a truncation, or restate over a multi-axis cartesian"
            ),
            Self::LhsDegenerate => {
                write!(f, "`Lhs` over a one-axis input is `Shuffle`; say `Shuffle`")
            }
            Self::TriviallyTrueFilter => write!(f, "the filter is always true; drop it"),
            Self::TriviallyFalseFilter => write!(
                f,
                "the filter is always false; the comprehension dispenses nothing"
            ),
            Self::SingletonCombinator { combinator } => write!(
                f,
                "`{combinator}` over one child is that child; the wrapper adds nothing"
            ),
            Self::EmptySource {
                var,
                source,
                reason,
            } => {
                match source {
                    Some(text) => write!(f, "`{var} in {text}` has no values")?,
                    None => write!(f, "`{var}` has no values")?,
                }
                if let Some(reason) = reason {
                    write!(f, ": {reason}")?;
                }
                write!(f, "; every composition it takes part in dispenses nothing")
            }
        }
    }
}

/// Where a comprehension reads a name (comprehension_forms.md §5 V3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadSite {
    /// A clause's source.
    Source {
        /// The clause's element name.
        clause: String,
        /// The source's text.
        source: String,
    },
    /// A filter's predicate.
    Predicate {
        /// The predicate's text.
        predicate: String,
    },
}

impl std::fmt::Display for ReadSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source { clause, source } => write!(f, "clause '{clause}' in `{source}`"),
            Self::Predicate { predicate } => write!(f, "predicate `{predicate}`"),
        }
    }
}

/// A name a comprehension reads where it does not bind it
/// ([`outer_reads`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameRead {
    /// The name.
    pub name: String,
    /// Where it is read.
    pub site: ReadSite,
    /// Whether it is a bare word in a predicate. A predicate reads a
    /// scope only through `{name}`, so no surface supplies a bare word.
    pub bare: bool,
    /// The known name nearest to it, which the refusal suggests: one the
    /// comprehension binds or the surface supplies, a few edits away
    /// ([`suggest_nearest`]). `None` where no known name is near, and on
    /// every read [`outer_reads`] lists.
    pub nearest: Option<String>,
}

/// Set each read's [`NameRead::nearest`] to the name of `known` nearest
/// to it, within a third of its length in single-character edits (at
/// least one, and fewer than its length, so a one-letter name is near
/// no other), the first of equally near names winning. A name the read
/// itself is, and a compiler-internal `__` name, is never suggested.
pub fn suggest_nearest<'a>(
    reads: &mut [NameRead],
    known: impl IntoIterator<Item = &'a str> + Clone,
) {
    for read in reads {
        read.nearest = nearest_name(&read.name, known.clone());
    }
}

/// The name of `known` nearest to `name`, by the rule
/// [`suggest_nearest`] applies to each read: within a third of its
/// length in single-character edits (at least one, and fewer than its
/// length), the first of equally near names winning, and never `name`
/// itself or a compiler-internal `__` name. `None` where no known name
/// is that near.
pub fn nearest_name<'a>(name: &str, known: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let len = name.chars().count();
    let limit = (len / 3).max(1);
    known
        .into_iter()
        .filter(|k| *k != name && !k.starts_with("__"))
        .map(|k| (crate::dsl::registry::edit_distance(name, k), k))
        .filter(|(d, _)| *d <= limit && *d < len)
        .min_by_key(|(d, _)| *d)
        .map(|(_, k)| k.to_string())
}

/// What a consumption surface supplies to the names a comprehension's
/// sources and predicates read (comprehension_forms.md §5 V3, §9.5).
#[derive(Clone, Copy)]
pub enum Surface<'a> {
    /// A coordinate stream or a scoped-kernel stream: no name.
    Stream,
    /// A `for` traversal: the names of the scope it opens in, which it
    /// captures when it opens. The function answers whether that scope
    /// has a name.
    Traversal(&'a dyn Fn(&str) -> bool),
}

impl Surface<'_> {
    /// Whether the surface supplies `name`.
    pub fn supplies(&self, name: &str) -> bool {
        match self {
            Surface::Stream => false,
            Surface::Traversal(has) => has(name),
        }
    }
}

/// Every name `c` reads where it does not bind it, in tree order, once
/// per place it is read (comprehension_forms.md §5 V3).
///
/// A clause's source reads the names evaluating it reads
/// ([`Source::names_read`](crate::iteration::comprehension::source::Source::names_read)):
/// a composed name's leaves, whose composition is read when the source
/// is evaluated, and a cursor's extent for `all(<cursor>)`. It reads
/// with the names the clauses before it in every
/// enclosing cartesian bind in front of it, the dependent product of
/// §3.2; a zip's and a union's operands see only what their enclosing
/// cartesians bind. A filter's predicate reads each tuple of its input,
/// so its `{name}` elements are bound by the names that input binds, and
/// a bare word in it is never bound. What remains is what the scope the
/// comprehension is evaluated in must supply.
pub fn outer_reads(c: &Comprehension) -> Vec<NameRead> {
    let mut out = Vec::new();
    collect_outer_reads(c, &mut Vec::new(), &mut out);
    out
}

fn collect_outer_reads(c: &Comprehension, before: &mut Vec<String>, out: &mut Vec<NameRead>) {
    match c {
        Comprehension::Clause { name, source } => {
            for read in source.names_read() {
                if !before.contains(&read) {
                    out.push(NameRead {
                        name: read,
                        site: ReadSite::Source {
                            clause: name.clone(),
                            source: source.to_text().unwrap_or_else(|| "<source>".into()),
                        },
                        bare: false,
                        nearest: None,
                    });
                }
            }
        }
        Comprehension::Cartesian { children } => {
            let depth = before.len();
            for child in children {
                collect_outer_reads(child, before, out);
                before.extend(child.coordinate_names());
            }
            before.truncate(depth);
        }
        Comprehension::Zip { children, .. } | Comprehension::Union { children } => {
            for child in children {
                collect_outer_reads(child, before, out);
            }
        }
        Comprehension::Filter { child, predicate } => {
            collect_outer_reads(child, before, out);
            let bound = child.coordinate_names();
            let reads = polydat_grammar::comprehension::predicate::predicate_reads(predicate);
            let site = || ReadSite::Predicate {
                predicate: predicate.clone(),
            };
            for name in reads.elements {
                if !bound.contains(&name) {
                    out.push(NameRead {
                        name,
                        site: site(),
                        bare: false,
                        nearest: None,
                    });
                }
            }
            for name in reads.bare {
                out.push(NameRead {
                    name,
                    site: site(),
                    bare: true,
                    nearest: None,
                });
            }
        }
        Comprehension::Order { child, .. } => collect_outer_reads(child, before, out),
    }
}

/// Every name a clause source or a filter predicate of `c` reads that
/// neither the comprehension binds where it is read nor `surface`
/// supplies, with where it is read, in tree order
/// (comprehension_forms.md §5 V3). Each is refused, on every surface
/// ([`check_names`]).
pub fn unresolved_names(c: &Comprehension, surface: Surface<'_>) -> Vec<NameRead> {
    outer_reads(c)
        .into_iter()
        .filter(|r| r.bare || !surface.supplies(&r.name))
        .collect()
}

/// V3 (comprehension_forms.md §5): every name a clause source or a
/// filter predicate of `c` reads is bound by the comprehension where it
/// is read, or supplied by `surface`. The error names each name that is
/// neither, with where it is read ([`unresolved_names`]), and suggests
/// the nearest of the names `c` binds ([`suggest_nearest`]);
/// [`check_names_in`] suggests from a scope's names too.
pub fn check_names(c: &Comprehension, surface: Surface<'_>) -> Result<(), ValidationError> {
    check_names_in(c, surface, &[])
}

/// [`check_names`] for a comprehension the surface evaluates in a scope
/// whose names are `scope`: the refusal suggests the nearest of the
/// names `c` binds and of `scope` for each name it refuses.
pub fn check_names_in(
    c: &Comprehension,
    surface: Surface<'_>,
    scope: &[String],
) -> Result<(), ValidationError> {
    let mut reads = unresolved_names(c, surface);
    if reads.is_empty() {
        return Ok(());
    }
    let own = c.coordinate_names();
    suggest_nearest(&mut reads, own.iter().chain(scope).map(String::as_str));
    Err(ValidationError::V3UnresolvedNames { reads })
}

/// Validate a comprehension AST as written (comprehension_forms.md §5).
///
/// V3 depends on the surface the comprehension is evaluated on, so it is
/// [`check_names`], which each surface's compile calls with what that
/// surface supplies; this function judges every other axiom.
///
/// In `Permissive` mode, V1-V9 errors abort with a typed
/// [`ValidationError`] and degenerate-composition warnings
/// accumulate into the [`ValidationReport`] of the returned
/// [`Validated`]. In `Strict` mode, the first warning is promoted to
/// an error.
///
/// The [`Validated`] it returns holds a copy of `c` and is what the
/// evaluators and the IR compiler take; this function is the only way
/// to obtain one from a tree.
pub fn validate(c: &Comprehension, mode: Mode) -> Result<Validated, ValidationError> {
    let report = validate_tree(c, mode)?;
    Ok(Validated {
        tree: c.clone(),
        report,
    })
}

/// V8, at the point of dispense (comprehension_forms.md §5): a
/// comprehension whose cardinality is continuous, or mixes continuous
/// axes with discrete ones, has no tuples to hand out until an
/// enclosing sampling order draws them, so a consumer that dispenses it
/// refuses it. [`validate`] does not make this check, because a
/// continuous comprehension is a valid thing to bind and then sample
/// in a derivation (§8.3); the `for` statement and the stream surface
/// do.
pub fn check_dispensable(c: &Comprehension) -> Result<(), ValidationError> {
    match c.metadata().cardinality {
        CardinalityClass::Continuous { .. }
        | CardinalityClass::ContinuousAtMost { .. }
        | CardinalityClass::Hybrid(_) => Err(ValidationError::V8ContinuousRequirement {
            reason: "it has no tuples to dispense until it is sampled; \
                     end it with a sampling order and a count, such as `order halton/16`"
                .to_string(),
        }),
        _ => Ok(()),
    }
}

fn validate_tree(c: &Comprehension, mode: Mode) -> Result<ValidationReport, ValidationError> {
    let mut report = ValidationReport {
        warnings: Vec::new(),
    };
    visit(c, &mut report)?;
    if mode == Mode::Strict
        && let Some(warning) = report.warnings.first()
    {
        // Strict-mode promotion (§5.8): the first degenerate
        // composition is the error.
        return Err(ValidationError::StrictWarning(warning.clone()));
    }
    Ok(report)
}

fn visit(c: &Comprehension, report: &mut ValidationReport) -> Result<(), ValidationError> {
    // Bottom-up: validate children first so each node sees
    // already-well-formed operands (comprehension_forms.md §4.1 C2).
    for child in c.children() {
        visit(child, report)?;
    }

    match c {
        Comprehension::Clause { name, source } => visit_clause(name, source, report),
        Comprehension::Cartesian { children } => visit_cartesian(children, report),
        Comprehension::Zip { children, mode } => visit_zip(children, *mode, report),
        Comprehension::Union { children } => visit_union(children, report),
        Comprehension::Filter { predicate, .. } => visit_filter(predicate, report),
        Comprehension::Order {
            child,
            strategy,
            truncation,
            ..
        } => visit_order(child, *strategy, *truncation, report),
    }
}

/// Why the integer range from `start` to `end` by `step`, closed when
/// `inclusive`, holds no value: its start is not short of its end in
/// the step's direction (comprehension_forms.md §3.1.2). A step other
/// than 1 is named, with the direction it walks, since a step that runs
/// away from the end is what empties a range whose start is before its
/// end.
pub(crate) fn empty_range_reason(start: i128, end: i128, step: i128, inclusive: bool) -> String {
    let side = match (step > 0, inclusive) {
        (true, false) => "not below",
        (true, true) => "past",
        (false, false) => "not above",
        (false, true) => "below",
    };
    let mut reason = format!("it starts at {start}, which is {side} its end {end}");
    if step != 1 {
        let direction = if step > 0 { "up" } else { "down" };
        reason.push_str(&format!(
            ", and its step of {step} walks {direction}, away from it"
        ));
    }
    reason
}

fn visit_clause(
    name: &str,
    source: &Source,
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    // Degenerate composition (§5.8): a source the construction
    // can already count, and the count is zero. Read off the
    // cardinality algebra rather than matched shape by shape, so a
    // source whose count is unknown is `Unbounded` and says nothing
    // here.
    if matches!(
        source.cardinality(),
        crate::iteration::comprehension::CardinalityClass::Bounded(0)
    ) {
        let reason = match source {
            Source::IntRange { lo, hi, step } => Some(empty_range_reason(
                i128::from(*lo),
                i128::from(*hi),
                i128::from(*step),
                false,
            )),
            _ => None,
        };
        report.warnings.push(ValidationWarning::EmptySource {
            var: name.to_string(),
            source: source.to_text(),
            reason,
        });
    }
    // V8, on the interval a continuous source draws from: an end that
    // is NaN, or a lower end not below the upper one, leaves no
    // interval with a measure to normalize (`Interval::defect`).
    // Inverted, it would also be sampled outside itself.
    let interval = match source {
        Source::ContinuousInterval { interval, .. } => Some(interval),
        Source::Distribution { support, .. } => Some(support),
        _ => None,
    };
    if let Some(defect) = interval.and_then(|i| i.defect()) {
        return Err(ValidationError::V8ContinuousRequirement {
            reason: format!("clause `{name}`: {defect}"),
        });
    }
    // V8 source-side check: continuous source must have an
    // integrable measure. Unbounded + Uniform is the canonical
    // failure case.
    if let Source::ContinuousInterval { interval, measure } = source
        && !measure.is_integrable(std::slice::from_ref(interval))
    {
        let _ = report; // no warning here; this is a hard error
        return Err(ValidationError::V8ContinuousRequirement {
            reason: format!(
                "continuous source has non-integrable measure: \
                 interval [{}, {}] + {:?}",
                interval.lo, interval.hi, measure
            ),
        });
    }
    // V8, on the declared measure: a named distribution's parameters
    // must be the measure's own (`MeasureName::parameter_names`), or
    // absent for the standard ones.
    if let Source::Distribution {
        distribution,
        params,
        ..
    } = source
        && let Err(reason) = distribution.resolve_params(params)
    {
        return Err(ValidationError::V8ContinuousRequirement { reason });
    }
    Ok(())
}

fn visit_cartesian(
    children: &[Comprehension],
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    check_disjoint_names("cartesian", children)?;
    if children.len() == 1 {
        report
            .warnings
            .push(ValidationWarning::SingletonCombinator {
                combinator: "cartesian",
            });
    }
    Ok(())
}

fn visit_zip(
    children: &[Comprehension],
    mode: ZipMode,
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    check_disjoint_names("zip", children)?;

    // V7: discrete-only children. We use the leaf-clause check
    // here as the cheapest reliable proxy: walk to find any
    // continuous source in any child.
    for child in children {
        if contains_continuous_source(child) {
            return Err(ValidationError::V7ZipCardinality {
                mode,
                reason: "zip children must all be discrete; \
                         a continuous source was found"
                    .to_string(),
            });
        }
    }

    if children.len() == 1 {
        report
            .warnings
            .push(ValidationWarning::SingletonCombinator { combinator: "zip" });
    }

    // No V6 here: a discrete child whose count the build does not know
    // (a source over a wire, a placeholder, a generator reading a name)
    // is a list once the traversal opens, so a Strict or Truncate zip
    // takes its count then, and a Strict mismatch is the traversal's
    // `ZipLengthMismatch` (comprehension_forms.md §3.3). A zip's own
    // count is unknown until then, which an enclosing non-`Lex` order
    // still refuses (V6, `visit_order`).
    Ok(())
}

/// The first `Strict` zip of `c` whose children's lengths are all known
/// and differ, as the V7 refusal a program's build gives it
/// (comprehension_forms.md §3.3, §5 V7): each child named by the names
/// it binds, with its length. A child's length is known when its
/// cardinality is `Bounded`: a literal list, a range over constants, a
/// source the build evaluated (`flatten_static_sources`), and the
/// combinations of those that keep a count. A child of unknown or
/// at-most count (a source over a wire, a filter) leaves the zip to the
/// traversal, which counts it when it opens. `None` when there is no
/// such zip.
///
/// Validation does not call this: a comprehension built in Rust is
/// held to the runtime's `ZipLengthMismatch` where it is evaluated. The
/// DSL calls it on every comprehension a program writes (`for`
/// statements, producers, folds, tile `@for`), after the sources the
/// build evaluates are evaluated, so a mismatch the build can see is
/// refused when the program is built.
pub fn strict_zip_mismatch(c: &Comprehension) -> Option<ValidationError> {
    if let Comprehension::Zip {
        children,
        mode: ZipMode::Strict,
    } = c
    {
        let lengths: Option<Vec<u64>> = children
            .iter()
            .map(|child| match child.metadata().cardinality {
                crate::iteration::comprehension::CardinalityClass::Bounded(n) => Some(n),
                _ => None,
            })
            .collect();
        if let Some(lengths) = lengths
            && lengths.windows(2).any(|w| w[0] != w[1])
        {
            let each: Vec<String> = children
                .iter()
                .zip(&lengths)
                .map(|(child, n)| {
                    let names = child.coordinate_names();
                    let named = if names.len() == 1 {
                        format!("`{}`", names[0])
                    } else {
                        format!("`({})`", names.join(", "))
                    };
                    format!("{named}: {n}")
                })
                .collect();
            return Some(ValidationError::V7ZipCardinality {
                mode: ZipMode::Strict,
                reason: format!(
                    "its children differ in length ({}), and a strict zip pairs them by \
                     position to the end of each; `zip_truncate` pairs them to the shortest, \
                     and `zip_cycle` repeats the shorter",
                    each.join(", ")
                ),
            });
        }
    }
    c.children().find_map(strict_zip_mismatch)
}

fn visit_union(
    children: &[Comprehension],
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    // V9 first: all children must be discrete.
    for child in children {
        if contains_continuous_source(child) {
            return Err(ValidationError::V9UnionClassMismatch {
                reason: "union children must all be discrete; \
                         a continuous source was found"
                    .to_string(),
            });
        }
    }

    // V2: identical tuple shape (same names, same order).
    if let Some(first) = children.first() {
        let expected = first.coordinate_names();
        for sibling in &children[1..] {
            let actual = sibling.coordinate_names();
            if actual != expected {
                return Err(ValidationError::V2ShapeMismatch { expected, actual });
            }
        }
    }

    if children.len() == 1 {
        report
            .warnings
            .push(ValidationWarning::SingletonCombinator {
                combinator: "union",
            });
    }
    Ok(())
}

/// `reason`, why the expression `bound` makes of the predicate `text`
/// does not parse, with each operand's name written as the placeholder
/// it binds (`{i}` for `__operand_0`), so the refusal names what the
/// predicate wrote: the operands are its whole placeholders that name a
/// name, composed ones among them, in order ([`bind_operands`]). Left as
/// it is where the two do not pair up.
///
/// [`bind_operands`]: crate::kernel::interp::bind_operands
fn as_written(text: &str, bound: &crate::kernel::interp::BoundOperands, reason: String) -> String {
    let written: Vec<&str> = polydat_grammar::comprehension::scan::placeholders_at_build(text)
        .into_iter()
        .filter(|p| p.whole)
        .map(|p| &text[p.span])
        .filter(|w| {
            let body = &w[1..w.len() - 1];
            body.contains('{') || crate::kernel::interp::is_name_path(body.trim())
        })
        .collect();
    if written.len() != bound.operands.len() {
        return reason;
    }
    // The last first, so `__operand_1` is not read inside `__operand_10`.
    bound
        .operands
        .iter()
        .zip(&written)
        .rev()
        .fold(reason, |r, ((name, _), w)| r.replace(name, w))
}

fn visit_filter(predicate: &str, report: &mut ValidationReport) -> Result<(), ValidationError> {
    // V3, the predicate's names against its input's tuples and the
    // surface's scope, is `check_names`.

    // §5.8 warnings for trivially-true / trivially-false
    // predicates: the literal texts "true" and "false" are the
    // bug-shaped cases this check recognizes.
    let trimmed = predicate.trim();
    // A predicate the predicate grammar does not take is evaluated as
    // an expression of the language once its placeholders are bound
    // (comprehension_forms.md §3.2); one that is no expression however
    // they are bound is refused here.
    if polydat_grammar::comprehension::predicate::parse_predicate(trimmed).is_err() {
        let reason =
            crate::kernel::interp::bind_operands(trimmed, |_| Some(crate::ast::Value::U64(0)))
                .map_err(|e| e.to_string())
                .and_then(|bound| {
                    polydat_grammar::lexer::lex(&bound.text)
                        .and_then(polydat_grammar::parser::parse_expression)
                        .map(|_| ())
                        .map_err(|reason| as_written(trimmed, &bound, reason))
                });
        if let Err(reason) = reason {
            return Err(ValidationError::PredicateSyntax {
                predicate: trimmed.to_string(),
                reason,
            });
        }
    }
    if trimmed.eq_ignore_ascii_case("true") {
        report.warnings.push(ValidationWarning::TriviallyTrueFilter);
    } else if trimmed.eq_ignore_ascii_case("false") {
        report
            .warnings
            .push(ValidationWarning::TriviallyFalseFilter);
    }

    Ok(())
}

fn visit_order(
    child: &Comprehension,
    strategy: StrategyName,
    truncation: Option<u64>,
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    // V4: per-strategy input-shape contract using the metadata
    // algebra. A strategy that selects from the shape reads through
    // the untruncated orders under it (§7.4 O1), and V5 looks through
    // one filter layer: the metadata is computed against what remains.
    let metadata_target = match super::strategies::ranked_filter(child, strategy) {
        Some((input, _)) => input,
        None => super::strategies::shape_input(child, strategy),
    };

    // V5 looks through one filter layer only: nested filters under a
    // non-Lex order are refused as written, before R6 could fold them.
    if !matches!(strategy, StrategyName::Lex)
        && matches!(metadata_target, Comprehension::Filter { .. })
    {
        return Err(ValidationError::V4InputShape {
            strategy,
            reason: "non-Lex strategy applied to nested filters; \
                     write them as one filter, `where p && q` \
                     (comprehension_forms.md §5 V5)"
                .to_string(),
        });
    }

    let target_metadata = metadata_target.metadata();
    check_strategy_input_shape(strategy, &target_metadata, report)?;

    // V6: non-Lex strategy requires bounded input. Now via
    // metadata cardinality (not the source-only direct check).
    if !matches!(strategy, StrategyName::Lex)
        && matches!(target_metadata.cardinality, CardinalityClass::Unbounded)
    {
        return Err(ValidationError::V6UnboundedDiscrete {
            operator: "order",
            cardinality: target_metadata.cardinality.clone(),
        });
    }

    // V8: continuous input requires sampling — wrapped order
    // with finite truncation is the discharge mechanism.
    let is_continuous = matches!(
        target_metadata.cardinality,
        CardinalityClass::Continuous { .. }
            | CardinalityClass::ContinuousAtMost { .. }
            | CardinalityClass::Hybrid(_)
    );
    if is_continuous {
        if truncation.is_none() {
            return Err(ValidationError::V8ContinuousRequirement {
                reason: "continuous comprehension requires order(_, \
                         sampling-strategy, Some(n)) with finite \
                         truncation"
                    .to_string(),
            });
        }
        if matches!(strategy, StrategyName::Lex) {
            return Err(ValidationError::V8ContinuousRequirement {
                reason: "Lex does not sample continuous inputs; use \
                         Halton / Sobol / Lhs / Shuffle / Extrema"
                    .to_string(),
            });
        }
    }

    Ok(())
}

/// Per-strategy V4 input-shape check using the metadata
/// algebra's `IndexFn` variants. Implements the per-strategy
/// table from comprehension_forms.md §3.6:
///
/// An order's output is a one-axis `Lattice` of its selection, so every
/// row below accepts it.
///
/// | Strategy | Accepted IndexFn |
/// |---|---|
/// | Lex | any (incl. None) |
/// | ReverseLex | any non-None discrete |
/// | Shuffle, Halton, Sobol | any non-None |
/// | Lhs | any non-None (Lattice multi-axis = native; 1-axis = degenerate) |
/// | Extrema | any non-None (Lattice ≥2 = native; 1-axis or non-Lattice = degenerate or continuous box) |
/// | Shells, Diagonal, Antidiagonal | non-None discrete only |
fn check_strategy_input_shape(
    strategy: StrategyName,
    metadata: &Metadata,
    report: &mut ValidationReport,
) -> Result<(), ValidationError> {
    // Lex accepts anything including None.
    if matches!(strategy, StrategyName::Lex) {
        return Ok(());
    }

    let idx = match &metadata.index_addressable {
        Some(i) => i,
        None => {
            return Err(ValidationError::V4InputShape {
                strategy,
                reason: "input has no closed-form index function \
                         (a filter's output, a dependent cartesian, or \
                         a truncated Lex order over one)"
                    .to_string(),
            });
        }
    };

    // Sobol's direction numbers cover a fixed number of axes; the
    // axis count is static, so this is refused here and not when the
    // traversal opens.
    if matches!(strategy, StrategyName::Sobol) {
        let axes = crate::iteration::comprehension::strategies::index_fn_dim(idx);
        let most = crate::iteration::comprehension::strategies::sobol::MAX_SOBOL_DIM;
        if axes > most {
            return Err(ValidationError::V4InputShape {
                strategy,
                reason: format!("sobol covers at most {most} axes; the input has {axes}"),
            });
        }
    }

    // Continuous / Hybrid acceptance per strategy.
    let has_continuous = idx.has_continuous_axis();
    if has_continuous {
        match strategy {
            // Index-sampling that accepts continuous.
            StrategyName::Shuffle
            | StrategyName::Halton
            | StrategyName::Sobol
            | StrategyName::Lhs => {}
            // Extrema accepts continuous boxes (§3.6).
            StrategyName::Extrema => {}
            // Everything else rejects continuous.
            StrategyName::ReverseLex
            | StrategyName::Shells
            | StrategyName::Diagonal
            | StrategyName::Antidiagonal => {
                return Err(ValidationError::V4InputShape {
                    strategy,
                    reason: format!("{} does not accept continuous input", strategy.as_str()),
                });
            }
            StrategyName::Lex => unreachable!("Lex handled above"),
        }
        // Continuous + Lhs/Extrema on 1-D is the same kind of
        // degenerate as discrete 1-D; emit a warning.
        if matches!(strategy, StrategyName::Lhs | StrategyName::Extrema) {
            let dim = continuous_dim(idx);
            if dim < 2 {
                if matches!(strategy, StrategyName::Lhs) {
                    report.warnings.push(ValidationWarning::LhsDegenerate);
                } else {
                    report
                        .warnings
                        .push(ValidationWarning::DegenerateGeometric { strategy });
                }
            }
        }
        return Ok(());
    }

    // Discrete path.
    // Lattice-geometric strategies require Lattice IndexFn.
    if strategy.is_lattice_geometric() {
        match idx {
            IndexFn::Lattice { axis_sizes } => {
                if axis_sizes.len() < 2 {
                    report
                        .warnings
                        .push(ValidationWarning::DegenerateGeometric { strategy });
                }
            }
            // Concatenation (union) is V4-rejected for lattice-
            // geometric — heterogeneous index space.
            IndexFn::Concatenation { .. } => {
                return Err(ValidationError::V4InputShape {
                    strategy,
                    reason: format!(
                        "{} requires a cartesian input; got union",
                        strategy.as_str()
                    ),
                });
            }
            // Lockstep / Modular (zip) — 1-D index space; these
            // strategies in 1-D collapse degenerately, but per
            // §5.8 we allow with warning rather than rejecting.
            IndexFn::Lockstep { .. } | IndexFn::Modular { .. } => {
                report
                    .warnings
                    .push(ValidationWarning::DegenerateGeometric { strategy });
            }
            // Unreachable: continuous handled above.
            IndexFn::Continuous { .. } | IndexFn::Hybrid { .. } => unreachable!(),
        }
        return Ok(());
    }

    // Lhs on discrete: degenerate over 1-axis Lattice / Lockstep / Modular.
    if matches!(strategy, StrategyName::Lhs) {
        match idx {
            IndexFn::Lattice { axis_sizes } if axis_sizes.len() < 2 => {
                report.warnings.push(ValidationWarning::LhsDegenerate);
            }
            IndexFn::Lockstep { .. } | IndexFn::Modular { .. } => {
                report.warnings.push(ValidationWarning::LhsDegenerate);
            }
            _ => {}
        }
    }

    // ReverseLex / Shuffle / Halton / Sobol on any non-None
    // discrete IndexFn: always accepted (no degeneracy
    // warning).
    Ok(())
}

fn continuous_dim(idx: &IndexFn) -> usize {
    match idx {
        IndexFn::Continuous { intervals, .. } => intervals.len(),
        IndexFn::Hybrid {
            discrete_axes,
            continuous_axes,
            ..
        } => discrete_axes.len() + continuous_axes.len(),
        _ => 0,
    }
}

fn check_disjoint_names(
    combinator: &'static str,
    children: &[Comprehension],
) -> Result<(), ValidationError> {
    let mut seen: Vec<String> = Vec::new();
    for child in children {
        for name in child.coordinate_names() {
            if seen.contains(&name) {
                return Err(ValidationError::V1DuplicateName { combinator, name });
            }
            seen.push(name);
        }
    }
    Ok(())
}

fn contains_continuous_source(c: &Comprehension) -> bool {
    match c {
        Comprehension::Clause { source, .. } => source.is_continuous(),
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => children.iter().any(contains_continuous_source),
        Comprehension::Filter { child, .. } => contains_continuous_source(child),
        // A sampling order over a continuous space yields the samples
        // it drew, which are discrete: what is under it is no longer a
        // continuous source to whatever is above it (§5 V7 form (a),
        // V9).
        Comprehension::Order { child, .. } => {
            contains_continuous_source(child)
                && matches!(
                    c.metadata().cardinality,
                    CardinalityClass::Continuous { .. }
                        | CardinalityClass::ContinuousAtMost { .. }
                        | CardinalityClass::Hybrid(_)
                )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
    use crate::iteration::comprehension::source::{LiteralValue, Source};

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    fn empty_warnings(c: &Comprehension) -> Vec<String> {
        validate(c, Mode::Permissive)
            .expect("an empty source is degenerate, not invalid")
            .warnings()
            .iter()
            .filter_map(|w| match w {
                ValidationWarning::EmptySource { var, .. } => Some(var.clone()),
                _ => None,
            })
            .collect()
    }

    /// A source the construction can already count as empty is a
    /// degenerate composition, warned and not refused.
    #[test]
    fn a_provably_empty_source_warns() {
        assert_eq!(empty_warnings(&clause("x", &[])), ["x"]);
        assert_eq!(
            empty_warnings(&Comprehension::clause(
                "k",
                Source::IntRange {
                    lo: 5,
                    hi: 5,
                    step: 1,
                },
            )),
            ["k"],
            "a half-open range over no values is the same fact"
        );
    }

    /// The rule reads the cardinality algebra, so a source whose count
    /// is not known at construction says nothing here. Its emptiness,
    /// if any, is the evaluator's to report.
    #[test]
    fn a_source_of_unknown_count_does_not_warn() {
        let generator = Comprehension::clause(
            "g",
            Source::Generator {
                expr: "matching_profiles('a')".into(),
                cardinality_hint: None,
            },
        );
        assert!(empty_warnings(&generator).is_empty());

        let param = Comprehension::clause(
            "p",
            Source::WorkloadParamList {
                name: "sizes".into(),
                len_hint: None,
            },
        );
        assert!(empty_warnings(&param).is_empty());
    }

    /// A generator the compile did count, and counted as zero, is
    /// known at construction and warns like a literal.
    #[test]
    fn a_generator_counted_as_zero_warns() {
        let counted = Comprehension::clause(
            "g",
            Source::Generator {
                expr: "matching_profiles('nope')".into(),
                cardinality_hint: Some(0),
            },
        );
        assert_eq!(empty_warnings(&counted), ["g"]);
    }

    /// Non-blocking by default, the error under `Strict` — the same
    /// duality every other degenerate composition has.
    #[test]
    fn an_empty_source_is_the_error_under_strict() {
        let c = clause("x", &[]);
        assert!(validate(&c, Mode::Permissive).is_ok());
        match validate(&c, Mode::Strict) {
            Err(ValidationError::StrictWarning(ValidationWarning::EmptySource { var, .. })) => {
                assert_eq!(var, "x");
            }
            other => panic!("expected the empty source to be the strict error, got {other:?}"),
        }
    }

    /// An empty integer range says why it is empty: its start and end,
    /// and a step other than 1 with the direction it walks; a literal
    /// list says nothing more than that it is empty.
    #[test]
    fn an_empty_range_says_why() {
        let reason = |lo, hi, step| {
            let c = Comprehension::clause("x", Source::IntRange { lo, hi, step });
            match validate(&c, Mode::Permissive).unwrap().warnings() {
                [ValidationWarning::EmptySource { reason, .. }] => reason.clone(),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(
            reason(5, 5, 1).as_deref(),
            Some("it starts at 5, which is not below its end 5")
        );
        assert_eq!(
            reason(10, 0, 3).as_deref(),
            Some(
                "it starts at 10, which is not below its end 0, and its step of 3 walks up, away from it"
            )
        );
        assert_eq!(
            reason(0, 10, -1).as_deref(),
            Some(
                "it starts at 0, which is not above its end 10, and its step of -1 walks down, \
                 away from it"
            )
        );
        let empty = clause("x", &[]);
        match validate(&empty, Mode::Permissive).unwrap().warnings() {
            [w @ ValidationWarning::EmptySource { reason: None, .. }] => assert_eq!(
                w.to_string(),
                "`x in []` has no values; every composition it takes part in dispenses nothing"
            ),
            other => panic!("{other:?}"),
        }
    }

    /// Nested, so a host sees which clause of a product is the cause.
    #[test]
    fn an_empty_clause_is_named_inside_a_cartesian() {
        let c = Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[])]);
        assert_eq!(empty_warnings(&c), ["b"]);
    }

    fn continuous_clause(name: &str) -> Comprehension {
        Comprehension::clause(
            name,
            Source::ContinuousInterval {
                interval: Interval::closed(0.0, 1.0),
                measure: ProductMeasure::Uniform,
            },
        )
    }

    #[test]
    fn v1_rejects_duplicate_names_in_cartesian() {
        let bad = Comprehension::cartesian(vec![clause("k", &[1]), clause("k", &[2])]);
        let result = validate(&bad, Mode::Permissive);
        assert!(matches!(
            result,
            Err(ValidationError::V1DuplicateName {
                combinator: "cartesian",
                ..
            })
        ));
    }

    #[test]
    fn v1_accepts_disjoint_names() {
        let ok = Comprehension::cartesian(vec![clause("k", &[1]), clause("limit", &[10])]);
        assert!(validate(&ok, Mode::Permissive).is_ok());
    }

    #[test]
    fn v2_rejects_union_shape_mismatch() {
        let bad = Comprehension::union(vec![
            Comprehension::cartesian(vec![clause("k", &[1]), clause("limit", &[10])]),
            Comprehension::cartesian(vec![clause("limit", &[100]), clause("k", &[100])]),
        ]);
        let result = validate(&bad, Mode::Permissive);
        assert!(matches!(
            result,
            Err(ValidationError::V2ShapeMismatch { .. })
        ));
    }

    #[test]
    fn v2_accepts_matching_union_shape() {
        let ok = Comprehension::union(vec![
            Comprehension::cartesian(vec![clause("k", &[1]), clause("limit", &[10])]),
            Comprehension::cartesian(vec![clause("k", &[100]), clause("limit", &[100])]),
        ]);
        assert!(validate(&ok, Mode::Permissive).is_ok());
    }

    #[test]
    fn v4_rejects_lattice_geometric_over_union() {
        let bad = Comprehension::order(
            Comprehension::union(vec![clause("k", &[1, 2, 3]), clause("k", &[10, 20, 30])]),
            StrategyName::Extrema,
            Some(2),
        );
        assert!(matches!(
            validate(&bad, Mode::Permissive),
            Err(ValidationError::V4InputShape {
                strategy: StrategyName::Extrema,
                ..
            })
        ));
    }

    #[test]
    fn v4_lattice_geometric_over_1axis_warns_not_errors() {
        let degenerate =
            Comprehension::order(clause("k", &[1, 2, 3]), StrategyName::Extrema, Some(2));
        let report = validate(&degenerate, Mode::Permissive).unwrap();
        assert!(report.warnings().iter().any(|w| matches!(
            w,
            ValidationWarning::DegenerateGeometric {
                strategy: StrategyName::Extrema
            }
        )));
    }

    #[test]
    fn v4_strict_mode_promotes_warning() {
        let degenerate =
            Comprehension::order(clause("k", &[1, 2, 3]), StrategyName::Extrema, Some(2));
        assert!(validate(&degenerate, Mode::Strict).is_err());
    }

    #[test]
    fn v7_rejects_continuous_in_zip() {
        let bad = Comprehension::zip(
            vec![continuous_clause("alpha"), continuous_clause("beta")],
            ZipMode::Strict,
        );
        assert!(matches!(
            validate(&bad, Mode::Permissive),
            Err(ValidationError::V7ZipCardinality { .. })
        ));
    }

    /// A continuous comprehension is valid to hold and is refused at
    /// the point of dispense until a sampling order draws from it; a
    /// discrete one, and a sampled continuous one, are dispensable.
    #[test]
    fn a_continuous_comprehension_is_not_dispensable_until_sampled() {
        let bare = continuous_clause("theta");
        assert!(validate(&bare, Mode::Permissive).is_ok());
        let err = check_dispensable(&bare).unwrap_err();
        assert!(
            matches!(err, ValidationError::V8ContinuousRequirement { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("order halton/16"), "{err}");
        let sampled = Comprehension::order(bare, StrategyName::Halton, Some(8));
        assert!(check_dispensable(&sampled).is_ok());
    }

    /// A union and a zip take sampled continuous spaces, whose outputs
    /// are discrete, and still refuse a continuous one (V7, V9).
    #[test]
    fn a_union_and_a_zip_take_sampled_continuous_spaces() {
        let sampled = |name: &str| {
            Comprehension::order(continuous_clause(name), StrategyName::Halton, Some(3))
        };
        let union = Comprehension::union(vec![sampled("a"), sampled("a")]);
        assert!(validate(&union, Mode::Permissive).is_ok());
        let zip = Comprehension::zip(vec![sampled("a"), sampled("b")], ZipMode::Strict);
        assert!(validate(&zip, Mode::Permissive).is_ok());
        let bad = Comprehension::union(vec![sampled("a"), continuous_clause("a")]);
        assert!(matches!(
            validate(&bad, Mode::Permissive),
            Err(ValidationError::V9UnionClassMismatch { .. })
        ));
    }

    #[test]
    fn v8_rejects_continuous_without_sampling() {
        // Continuous clause at the outermost level — no order.
        let bad = continuous_clause("theta");
        assert!(validate(&bad, Mode::Permissive).is_ok());
        // The error fires at the outermost reachable point; for
        // a bare clause we need a wrapping check the consumer
        // does. Wrap it in order(Lex, None) — Lex doesn't sample
        // continuous; V8 fires.
        let bad_lex = Comprehension::order(continuous_clause("theta"), StrategyName::Lex, None);
        assert!(matches!(
            validate(&bad_lex, Mode::Permissive),
            Err(ValidationError::V8ContinuousRequirement { .. })
        ));
    }

    /// V8 refuses an interval with no measure to draw from, naming the
    /// interval: inverted, empty, a single point, or with a NaN end,
    /// of a uniform source and of a measure restricted to it alike.
    #[test]
    fn v8_refuses_an_interval_without_positive_width() {
        use crate::iteration::comprehension::cardinality::MeasureName;
        for (interval, says) in [
            (Interval::half_open(1.0, 0.0), "[1.0, 0.0) is inverted"),
            (Interval::half_open(1.0, 1.0), "[1.0, 1.0) has no width"),
            (Interval::closed(1.0, 1.0), "[1.0, 1.0] has no width"),
            (Interval::closed(f64::NAN, 1.0), "not a number"),
        ] {
            let uniform = Comprehension::clause(
                "x",
                Source::ContinuousInterval {
                    interval: interval.clone(),
                    measure: ProductMeasure::Uniform,
                },
            );
            let restricted = Comprehension::clause(
                "x",
                Source::Distribution {
                    distribution: MeasureName::Normal,
                    support: interval.clone(),
                    params: vec![0.0, 1.0],
                },
            );
            for clause in [uniform, restricted] {
                let sampled = Comprehension::order(clause, StrategyName::Halton, Some(2));
                let err = validate(&sampled, Mode::Permissive).unwrap_err();
                assert!(
                    matches!(err, ValidationError::V8ContinuousRequirement { .. }),
                    "{err}"
                );
                assert!(err.to_string().contains(says), "{err}");
            }
        }
    }

    /// The message of `ContextRequired` is one line, as its sibling's
    /// is.
    #[test]
    fn a_context_required_message_is_one_line() {
        let err = ValidationError::ContextRequired {
            name: "k".into(),
            references: vec!["n".into()],
        };
        let text = err.to_string();
        assert!(!text.contains('\n') && !text.contains("  "), "{text:?}");
        assert!(text.contains("has none: traverse it with `for`"), "{text}");
    }

    #[test]
    fn v8_accepts_continuous_with_sampling() {
        let ok = Comprehension::order(
            Comprehension::cartesian(vec![continuous_clause("alpha"), continuous_clause("beta")]),
            StrategyName::Halton,
            Some(100),
        );
        assert!(validate(&ok, Mode::Permissive).is_ok());
    }

    #[test]
    fn v8_rejects_unbounded_uniform_at_source() {
        let bad = Comprehension::clause(
            "x",
            Source::ContinuousInterval {
                interval: Interval {
                    lo: 0.0,
                    hi: f64::INFINITY,
                    lo_open: false,
                    hi_open: true,
                },
                measure: ProductMeasure::Uniform,
            },
        );
        assert!(matches!(
            validate(&bad, Mode::Permissive),
            Err(ValidationError::V8ContinuousRequirement { .. })
        ));
    }

    #[test]
    fn v9_rejects_continuous_in_union() {
        let bad = Comprehension::union(vec![
            Comprehension::cartesian(vec![continuous_clause("k"), continuous_clause("limit")]),
            Comprehension::cartesian(vec![continuous_clause("k"), continuous_clause("limit")]),
        ]);
        // Note: this also trips V9 via continuous-in-union before V2 even fires.
        assert!(matches!(
            validate(&bad, Mode::Permissive),
            Err(ValidationError::V9UnionClassMismatch { .. })
        ));
    }

    #[test]
    fn singleton_combinator_warns() {
        let degenerate = Comprehension::cartesian(vec![clause("k", &[1, 2])]);
        let report = validate(&degenerate, Mode::Permissive).unwrap();
        assert!(report.warnings().iter().any(|w| matches!(
            w,
            ValidationWarning::SingletonCombinator {
                combinator: "cartesian"
            }
        )));
    }

    #[test]
    fn trivially_true_filter_warns() {
        let degenerate = Comprehension::filter(clause("k", &[1, 2]), "true");
        let report = validate(&degenerate, Mode::Permissive).unwrap();
        assert!(
            report
                .warnings()
                .iter()
                .any(|w| matches!(w, ValidationWarning::TriviallyTrueFilter))
        );
    }

    fn generator(name: &str, expr: &str) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Generator {
                expr: expr.into(),
                cardinality_hint: None,
            },
        )
    }

    fn unresolved(c: &Comprehension, surface: Surface<'_>) -> Vec<(String, bool)> {
        match check_names(c, surface) {
            Ok(()) => Vec::new(),
            Err(ValidationError::V3UnresolvedNames { reads }) => {
                reads.into_iter().map(|r| (r.name, r.bare)).collect()
            }
            Err(other) => panic!("expected V3, got {other}"),
        }
    }

    /// A source reads with the clauses before it in its cartesian bound,
    /// and a predicate with its input's tuple bound; a stream supplies
    /// nothing else.
    #[test]
    fn v3_binds_earlier_axes_for_sources_and_the_tuple_for_predicates() {
        let dependent = Comprehension::cartesian(vec![
            clause("a", &[1, 2]),
            generator("b", "0..{a}"),
            generator("c", "0..{b}"),
        ]);
        assert!(check_names(&dependent, Surface::Stream).is_ok());
        let filtered = Comprehension::filter(dependent.clone(), "{a} < {c}");
        assert!(check_names(&filtered, Surface::Stream).is_ok());
        // A later axis is not bound before it, and a zip's operands do
        // not bind for each other.
        let later = Comprehension::cartesian(vec![generator("b", "0..{a}"), clause("a", &[1])]);
        assert_eq!(
            unresolved(&later, Surface::Stream),
            [("a".to_string(), false)]
        );
        let zipped = Comprehension::zip(
            vec![clause("a", &[1]), generator("b", "0..{a}")],
            ZipMode::Truncate,
        );
        assert_eq!(
            unresolved(&zipped, Surface::Stream),
            [("a".to_string(), false)]
        );
        // A predicate over one axis of a cartesian reads that axis only.
        let inner = Comprehension::cartesian(vec![
            clause("a", &[1, 2]),
            Comprehension::filter(clause("b", &[1, 2]), "{b} < {a}"),
        ]);
        assert_eq!(
            unresolved(&inner, Surface::Stream),
            [("a".to_string(), false)]
        );
    }

    /// A traversal supplies the names of the scope it opens in; a bare
    /// word in a predicate is a name no surface supplies.
    #[test]
    fn v3_closes_names_over_the_surface() {
        let c = Comprehension::filter(
            Comprehension::cartesian(vec![clause("k", &[1, 2]), generator("j", "0..{n}")]),
            "{k} < {limit} && {k} != s1",
        );
        assert_eq!(
            unresolved(&c, Surface::Stream),
            [
                ("n".to_string(), false),
                ("limit".to_string(), false),
                ("s1".to_string(), true)
            ]
        );
        let scope = |n: &str| n == "n" || n == "limit" || n == "s1";
        assert_eq!(
            unresolved(&c, Surface::Traversal(&scope)),
            [("s1".to_string(), true)]
        );
        let quoted = Comprehension::filter(
            Comprehension::cartesian(vec![clause("k", &[1, 2]), generator("j", "0..{n}")]),
            "{k} < {limit} && {k} != \"s1\"",
        );
        assert!(check_names(&quoted, Surface::Traversal(&scope)).is_ok());
        let err = check_names(&c, Surface::Stream).unwrap_err().to_string();
        assert!(err.starts_with("V3:"), "{err}");
        assert!(err.contains("`n` read by clause 'j' in `0..{n}`"), "{err}");
        assert!(
            err.contains("`limit` read by predicate `{k} < {limit} && {k} != s1`"),
            "{err}"
        );
        assert!(err.contains("as in `\"s1\"`"), "{err}");
    }

    /// A call's callee, a cast's type, and `true` are not names; a
    /// callee's arguments are.
    #[test]
    fn v3_reads_opaque_expressions_as_the_language_does() {
        let c = Comprehension::filter(
            clause("k", &[1, 2]),
            "u64_add({k}, width) > 1 && {k} as f64 > 0.5 && true",
        );
        assert_eq!(
            unresolved(&c, Surface::Stream),
            [("width".to_string(), true)]
        );
    }
}

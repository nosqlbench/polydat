// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Compile-time support for the `for` construct (for_traversal.md §4):
//! element typing, body-to-child-program lowering, and the metadata a
//! parent program carries for each traversal and producer.
//!
//! A `for` body compiles once, at parent compile time, into the
//! interpreter's child [`PolydatProgram`] keyed by the statement's
//! lexical position, and once per other engine, at the first
//! activation on that engine (for_traversal.md §5.1). Its element names
//! become `IterationExtern` inputs typed from the comprehension's
//! sources; outer wires it references become cascade externs typed from
//! the parent's manifest. Activation otherwise only allocates state
//! over that program.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crate::ast::PortType;
use crate::iteration::comprehension::eval_source::EvalError;
use crate::iteration::comprehension::flatten::flatten_static_sources;
use crate::iteration::comprehension::runtime::RuntimeError;
use crate::iteration::comprehension::source::{LiteralValue, Source};
use crate::iteration::comprehension::{
    Comprehension, Mode as ValidationMode, StreamerValue, Validated, ValidationError,
    ValidationWarning,
};
use crate::kernel::interp::{Lookup, NoScope};
use crate::kernel::{BuildWarning, PolydatProgram};

use super::ast::{
    Arg, Binding, BindingAuthor, BindingModifier, CallExpr, Expr, ExternPort, ForSource,
    ForSourceKind, ForStmt, InputDecl, PolydatFile, Statement,
};
use super::lexer::Span;
use super::refs::{ProjectionRef, collect_projection_refs};

/// A compiled traversal: one `for` statement and the child program its
/// body lowered to.
#[derive(Debug, Clone)]
pub struct Traversal {
    /// Lexical position of the `for` statement in its parent.
    pub span: Span,
    /// The text after `for`, as written.
    pub source_text: String,
    /// The comprehension traversed, with a producer reference already
    /// resolved to the producer's comprehension, as the lowering
    /// validated it ([`resolve_source_with`]): the proof an activation
    /// hands the evaluator when it opens the traversal
    /// (comprehension_forms.md §9.6).
    pub comprehension: Validated,
    /// Element names and their compile-time types, in tuple order.
    pub elements: Vec<(String, PortType)>,
    /// Outer wires the body references, with the parent's types. Bound
    /// from the parent at activation.
    pub cascade: Vec<(String, PortType)>,
    /// The body's program on the interpreter. Compiled once; every
    /// interpreter activation shares it.
    pub program: Arc<PolydatProgram>,
    /// The body as the parent compiled it, for activations on the other
    /// engines (engines.md §3.6): compiled once per engine, on the
    /// first activation that asks.
    pub body: Arc<BodySource>,
    /// The comprehension's filters' predicates, built with the
    /// traversal and kept with their kernels across every opening of it,
    /// on every engine and by every kernel over the program
    /// ([`PredicateKernels`](crate::iteration::comprehension::runtime::PredicateKernels)):
    /// a clone of the traversal, which each opening takes, shares them.
    pub(crate) predicates: Arc<crate::iteration::comprehension::runtime::PredicateKernels>,
}

/// A traversal body as its parent compiled it: the child file and the
/// compiler settings the parent used, so the same body compiles on any
/// engine, once, keyed by the engine as the interpreter's program is
/// keyed by the body's position (for_traversal.md §5.1).
pub struct BodySource {
    pub(crate) file: PolydatFile,
    pub(crate) source_text: String,
    pub(crate) source_dir: Option<std::path::PathBuf>,
    /// The parent program's own file, which module resolution takes no
    /// module from in the body either.
    pub(crate) program_file: Option<std::path::PathBuf>,
    pub(crate) lib_paths: Vec<std::path::PathBuf>,
    pub(crate) strict: bool,
    pub(crate) context_label: String,
    pub(crate) cursor_limit: Option<u64>,
    pub(crate) pragmas: super::pragmas::PragmaSet,
    /// The modules the parent program had resolved when the body was
    /// lowered, its own definitions included, so the body sees them
    /// wherever it compiles, as the parent did.
    pub(super) modules: HashMap<String, super::modules::ResolvedModule>,
    /// The body's program per engine, built on first use, and whether
    /// it was built to run as rounds over its slots
    /// ([`Self::rounds_program_on`]).
    pub(crate) programs:
        Mutex<HashMap<(crate::Engine, bool), Arc<dyn crate::kernel::KernelProgram>>>,
    /// The compile ledger of the tree, for the body's programs on every
    /// engine.
    pub(crate) ledger: Arc<crate::kernel::CompileLedger>,
    /// The resource scope of the tree, which the body's nodes reach on
    /// every engine.
    pub(crate) resources: crate::resource::ResourceScope,
    /// The body's fold record: the first program built from the body,
    /// on whichever engine, folds its compile-constant steps and writes
    /// their values here, and every later program takes them from here
    /// and runs none of the steps (engines.md §3.1).
    pub(crate) folds: Arc<crate::kernel::FoldRecord>,
    /// Where the warnings of the build its programs raise are written,
    /// for a body the compiler wrote as text (a tile's projection body, a
    /// `fold`'s body, a function applied), whose own lines and columns
    /// are the text's and not the program's
    /// ([`WarningSite`](super::compile::WarningSite)); `None` for a `for`
    /// body, whose statements keep the program's positions.
    pub(crate) warning_site: Option<super::compile::WarningSite>,
}

impl BodySource {
    /// The body's source as the parent lowered it: the implicit `cycle`
    /// input, one extern per element and per cascaded wire, then the
    /// body's statements.
    pub fn source_text(&self) -> &str {
        &self.source_text
    }

    /// The body's program on `engine`, compiled on the first call for
    /// that engine and shared by every use after it.
    ///
    /// One body, one fold. The first program built here, on whichever
    /// engine asks first, evaluates the body's compile-constant steps
    /// and records their values; a program built after it for another
    /// engine is given those values and evaluates none of the steps, so
    /// a compile-constant side channel in the body fires once, not once
    /// per engine (engines.md §3.1).
    ///
    /// One body, one carrier. A `for` body and a tile's projection
    /// body are the same thing — a statement list compiled once per
    /// engine against the settings the parent compiled under — and
    /// they reach it through here, so a tile body renders on the engine
    /// of the kernel rendering it (polytile.md §7.2).
    pub fn program_on(
        &self,
        engine: crate::Engine,
    ) -> Result<Arc<dyn crate::kernel::KernelProgram>, crate::KernelError> {
        self.program_built(engine, None)
    }

    /// The body's program on `engine` built to run as rounds over its
    /// slots, as a `fold` runs its body (comprehension_forms.md
    /// §9.5.5): the program [`Self::program_on`] builds, whose raw pure
    /// native kernel also holds a function that runs every unit of a
    /// run as one, and keeps in its slots of a round only what the
    /// round reads after it, the body's outputs the fold takes as its
    /// accumulator, and, for a fold of one element, a loop that runs a
    /// range's rounds ([`RoundsSpec`](crate::compile::assembly::RoundsSpec)).
    /// Compiled on the first call for that engine, and folded once with
    /// every other program of the body; a body is one fold's, so every
    /// call names the same `rounds`.
    pub(crate) fn rounds_program_on(
        &self,
        engine: crate::Engine,
        rounds: &crate::compile::assembly::RoundsSpec,
    ) -> Result<Arc<dyn crate::kernel::KernelProgram>, crate::KernelError> {
        self.program_built(engine, Some(rounds))
    }

    /// The body's program on `engine`, built for the rounds `rounds`
    /// describes or not for rounds, on the first call and shared after.
    fn program_built(
        &self,
        engine: crate::Engine,
        rounds: Option<&crate::compile::assembly::RoundsSpec>,
    ) -> Result<Arc<dyn crate::kernel::KernelProgram>, crate::KernelError> {
        let key = (engine, rounds.is_some());
        let mut programs = self
            .programs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(program) = programs.get(&key) {
            return Ok(program.clone());
        }
        let program =
            super::compile::Compiler::compile_body_on(self, engine, rounds)?.into_program();
        programs.insert(key, program.clone());
        Ok(program)
    }

    /// A body from the parts the compiler that lowered it holds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        file: PolydatFile,
        source_text: String,
        source_dir: Option<std::path::PathBuf>,
        program_file: Option<std::path::PathBuf>,
        lib_paths: Vec<std::path::PathBuf>,
        strict: bool,
        context_label: String,
        cursor_limit: Option<u64>,
        pragmas: super::pragmas::PragmaSet,
        modules: HashMap<String, super::modules::ResolvedModule>,
        ledger: Arc<crate::kernel::CompileLedger>,
        resources: crate::resource::ResourceScope,
        folds: Arc<crate::kernel::FoldRecord>,
        warning_site: Option<super::compile::WarningSite>,
    ) -> Self {
        BodySource {
            file,
            source_text,
            source_dir,
            program_file,
            lib_paths,
            strict,
            context_label,
            cursor_limit,
            pragmas,
            modules,
            programs: Mutex::new(HashMap::new()),
            ledger,
            resources,
            folds,
            warning_site,
        }
    }

    /// A body from its source text, under the default settings.
    ///
    /// The route for a body that reaches the runtime as text rather
    /// than from the compiler that lowered it — a tile skeleton's
    /// projection body, which travels in the `tile_render` node's
    /// serialized spec. `context_label` names it in a diagnostic. The
    /// body is a tree of its own, with a fresh compile ledger and
    /// resource scope, and a source of its own, with a fold record no
    /// other body shares.
    pub fn from_source(source: &str, context_label: &str) -> Result<Self, String> {
        Self::from_source_in(
            source,
            context_label,
            crate::kernel::CompileLedger::new(),
            crate::resource::ResourceScope::new(),
        )
    }

    /// A body from its source text, under the default settings, in the
    /// tree that `ledger` and `resources` belong to: its programs record
    /// on that ledger, and its nodes reach that scope.
    pub(crate) fn from_source_in(
        source: &str,
        context_label: &str,
        ledger: Arc<crate::kernel::CompileLedger>,
        resources: crate::resource::ResourceScope,
    ) -> Result<Self, String> {
        let tokens = super::lexer::lex(source)?;
        let file = super::parser::parse(tokens)?;
        Ok(BodySource {
            file,
            source_text: source.to_string(),
            source_dir: None,
            program_file: None,
            lib_paths: Vec::new(),
            strict: false,
            context_label: context_label.to_string(),
            cursor_limit: None,
            pragmas: super::pragmas::PragmaSet::default(),
            modules: HashMap::new(),
            programs: Mutex::new(HashMap::new()),
            ledger,
            resources,
            folds: crate::kernel::FoldRecord::new(),
            warning_site: None,
        })
    }
}

impl std::fmt::Debug for BodySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BodySource")
            .field("context", &self.context_label)
            .field("statements", &self.file.statements.len())
            .finish()
    }
}

impl Traversal {
    /// The body's program on `engine`, compiled on the first call for
    /// that engine and shared by every activation after it, as the
    /// interpreter's program is (for_traversal.md §5.1, §5.2), its own `for`
    /// statements included: an activation on any engine opens them.
    pub fn program_on(
        &self,
        engine: crate::Engine,
    ) -> Result<Arc<dyn crate::kernel::KernelProgram>, crate::KernelError> {
        if matches!(engine, crate::Engine::Interpreter(_)) {
            return Ok(self.program.clone());
        }
        self.body.program_on(engine)
    }
}

/// A producer binding, `name := for ...`, recorded on the program that
/// declares it so traversals over `name` resolve at compile time.
#[derive(Debug, Clone)]
pub struct Producer {
    /// The wire the producer binds.
    pub name: String,
    /// Where the binding appears.
    pub span: Span,
    /// The text after `for`, as written.
    pub source_text: String,
    /// The comprehension, with derivations resolved.
    pub comprehension: Comprehension,
}

/// Split a parsed file into the statements the parent compiles directly,
/// the `for` statements to lower into child programs, and the producer
/// bindings to record. Order within each group is preserved.
///
/// Producer bindings stay in the parent as `const name := streamer(...)`
/// calls carrying the resolved comprehension, so the wire exists with a
/// `Streamer` value on it (for_traversal.md §3.1). Derivations resolve against
/// producers bound earlier in the file, in document order. The streamer
/// carries every name a producer reads and does not bind as a name of
/// the file's scope (`StreamerValue::in_scope`): the compile refuses a
/// producer that reads a name the scope does not have
/// (comprehension_forms.md §5 V3), so no other kind reaches a wire.
pub fn strip_for_forms(
    file: &PolydatFile,
    mode: ValidationMode,
    scope: &dyn Lookup,
    warnings: &mut Vec<BuildWarning>,
) -> Result<(PolydatFile, Vec<ForStmt>, Vec<Producer>), String> {
    let mut parent = Vec::with_capacity(file.statements.len());
    let mut fors = Vec::new();
    let mut producers: Vec<Producer> = Vec::new();
    for stmt in &file.statements {
        match stmt {
            Statement::For(f) => fors.push(f.clone()),
            Statement::Binding(b) if matches!(b.value, Expr::For(_)) => {
                let Expr::For(source) = &b.value else {
                    unreachable!()
                };
                let (comprehension, found) = resolve_source_with(source, &producers, mode, scope)?;
                warnings.extend(found);
                let name = b.targets.join(",");
                let value = StreamerValue::in_scope(
                    source.to_text(),
                    comprehension.tree().clone(),
                    &|_| true,
                );
                parent.push(Statement::Binding(Binding {
                    targets: b.targets.clone(),
                    value: Expr::Call(CallExpr {
                        func: "streamer".into(),
                        args: vec![Arg::Positional(Expr::StringLit(value.to_json(), b.span))],
                        span: b.span,
                    }),
                    modifier: BindingModifier::CONST,
                    type_annotation: None,
                    span: b.span,
                    author: b.author,
                }));
                producers.push(Producer {
                    name,
                    span: b.span,
                    source_text: source.to_text(),
                    comprehension: comprehension.into_tree(),
                });
            }
            other => parent.push(other.clone()),
        }
    }
    Ok((PolydatFile { statements: parent }, fors, producers))
}

/// Resolve a traversal's source to a comprehension: inline text as is, a
/// producer reference to the producer bound in the same scope, and a
/// derivation to the base producer with its filter and order applied.
pub fn resolve_source(source: &ForSource, producers: &[Producer]) -> Result<Comprehension, String> {
    resolve_source_with(
        source,
        producers,
        ValidationMode::Permissive,
        &NoScope::new(),
    )
    .map(|(c, _)| c.into_tree())
}

/// [`resolve_source`] under a validation mode (comprehension_forms.md
/// §5.8): a strict compile refuses a degenerate composition, a
/// permissive one returns it as a warning of the build, for the ledger
/// and the compile event log.
///
/// The comprehension comes back as the [`Validated`] the validation
/// produced, which is what an evaluator takes (§9.6), with the build's
/// warnings on it, each placed at the statement that names it: the
/// validation report's, and an integer fold that wraps in a source the
/// build evaluates (polydat_grammar.md §6.2, [`WrappingFold`]), which
/// a strict compile refuses too. A clause the build counts as empty says
/// why when it can: a range's start and end, its step when that walks
/// away from the end, and a bound that wrapped. Its sources the compile
/// can evaluate, those that read no name or only names `scope`
/// resolves, are evaluated here ([`flatten_static_sources`]), and one
/// that fails is the error, as the traversal would report it
/// (`RuntimeError::SourceEval`), under the statement's head (§10.7.7).
/// A `Strict` zip whose children's lengths are all known then, and
/// differ, is refused too, with each child's length
/// ([`strict_zip_mismatch`]); one of a child the build cannot count is
/// the traversal's to check when it opens (§3.3).
///
/// [`WrappingFold`]: crate::kernel::WrappingFold
/// [`strict_zip_mismatch`]: crate::iteration::comprehension::validate::strict_zip_mismatch
pub fn resolve_source_with(
    source: &ForSource,
    producers: &[Producer],
    mode: ValidationMode,
    scope: &dyn Lookup,
) -> Result<(Validated, Vec<BuildWarning>), String> {
    let find = |name: &str| -> Result<Comprehension, String> {
        producers
            .iter()
            .rev()
            .find(|p| p.name == name)
            .map(|p| p.comprehension.clone())
            .ok_or_else(|| {
                let known: Vec<&str> = producers.iter().map(|p| p.name.as_str()).collect();
                format!(
                    "`for {}` at {}: no producer named '{name}' is bound in this scope{}",
                    source.to_text(),
                    source.span,
                    if known.is_empty() {
                        String::new()
                    } else {
                        format!("; producers here: {}", known.join(", "))
                    }
                )
            })
    };
    let at =
        |e: &dyn std::fmt::Display| format!("`for {}` at {}: {e}", source.to_text(), source.span);
    let comprehension = match &source.kind {
        ForSourceKind::Comprehension(c) => {
            // A source has one comprehension and renders its text from
            // it, so there is no separate text that could disagree.
            // What remains worth checking is the pair that makes the
            // rendering trustworthy: writing this tree and reading it
            // back must give this tree. A failure here is a gap between
            // the comprehension's renderer and its parser, not anything
            // the program did, and says so.
            let written = source.to_text();
            let from_text =
                crate::iteration::comprehension::spec::parse_comprehension_algebra(&written)
                    .map_err(|e| at(&e))?;
            if from_text != *c {
                return Err(at(&format!(
                    "this comprehension does not survive being written and read back: it writes \
                     as `{written}`, which reads as a different comprehension. That is an \
                     inconsistency between the comprehension renderer and parser, not an error \
                     in this program"
                )));
            }
            c.clone()
        }
        ForSourceKind::Producer(name) => find(name)?,
        // The modifiers apply to the producer's comprehension by the rule
        // they apply to an inline one's: in source order, and a `where`
        // over a filter, the producer's own or one written before it,
        // joins that filter (comprehension_forms.md §7.2 F1).
        ForSourceKind::Derived { base, modifiers } => {
            crate::iteration::comprehension::spec::apply_modifiers(find(base)?, modifiers)
                .map_err(|e| at(&e))?
        }
    };
    // A named generator whose arguments resolve here and which refuses
    // them is the compile's error, in the generator's words
    // (comprehension_forms.md §3.1.3).
    if let Some((_, message)) =
        crate::iteration::comprehension::flatten::first_refused_generator(&comprehension, scope)
    {
        return Err(at(&message));
    }
    // The sources the compile can evaluate are evaluated here, charged to
    // the program tree (comprehension_forms.md §10.7.0, §10.7.7): one
    // that references no name is traversed as what it evaluated to, and
    // one that fails is the compile's error, as the traversal would
    // report it.
    // The integer folds of the sources the build evaluates, read from
    // the sources as written, before evaluation replaces them.
    let wraps = super::wrap::source_wraps(&comprehension, scope, &source.span.to_string());
    let written = comprehension.clone();
    let comprehension = flatten_static_sources(&comprehension, scope).map_err(|e| match e {
        EvalError::EvalFailed {
            var,
            source,
            message,
        } => at(&RuntimeError::SourceEval {
            var,
            source,
            message,
        }),
        other => at(&other),
    })?;
    // Validation is a stage of the compile (comprehension_forms.md §5):
    // a comprehension that violates a V-axiom is refused at the
    // statement that names it, whether written inline or derived.
    // Validated permissively, so each warning can be told with what the
    // build knows of it before a strict compile refuses the first.
    let validated =
        crate::iteration::comprehension::validate(&comprehension, ValidationMode::Permissive)
            .map_err(|e| at(&e))?;
    // A strict zip whose children's lengths the build knows, and which
    // differ, could only fail when it opens: it is refused here, naming
    // each child's length (comprehension_forms.md §3.3).
    if let Some(e) =
        crate::iteration::comprehension::validate::strict_zip_mismatch(validated.tree())
    {
        return Err(at(&e));
    }
    let warnings: Vec<ValidationWarning> = validated
        .warnings()
        .iter()
        .map(|w| explain_empty(w.clone(), &written, &wraps, scope))
        .collect();
    // A fold is the warning of the statement that writes its source: an
    // inline comprehension's. A producer's is its binding's, which
    // reported it where it is written, and a statement over the producer
    // only reads it, as the reason its source is empty.
    let inline = matches!(source.kind, ForSourceKind::Comprehension(_));
    let folds = || wraps.iter().flat_map(|w| w.folds()).filter(move |_| inline);
    if mode == ValidationMode::Strict {
        if let Some(first) = warnings.first() {
            return Err(at(&ValidationError::StrictWarning(first.clone())));
        }
        if let Some(fold) = folds().next() {
            return Err(at(&format!("strict mode: {fold}")));
        }
    }
    let mut out: Vec<BuildWarning> = warnings
        .into_iter()
        .map(|warning| BuildWarning::Comprehension {
            source: source.to_text(),
            line: source.span.line,
            col: source.span.col,
            warning,
        })
        .collect();
    out.extend(folds().cloned().map(BuildWarning::WrappingFold));
    Ok((validated, out))
}

/// `warning` with the reason a clause the build evaluated is empty, when
/// it is an [`ValidationWarning::EmptySource`] that has none yet: for a
/// range the build computed, its start and end as evaluated, its step
/// when that walks away from the end, and each bound that wrapped
/// (`wraps`); for any other source the build evaluated, that it
/// evaluated to no values. `written` is the comprehension as written,
/// whose clause names the source; `scope` evaluates its operands.
fn explain_empty(
    warning: ValidationWarning,
    written: &Comprehension,
    wraps: &[super::wrap::ClauseWraps],
    scope: &dyn Lookup,
) -> ValidationWarning {
    let ValidationWarning::EmptySource {
        var,
        source,
        reason: None,
    } = warning
    else {
        return warning;
    };
    let mut reason = None;
    if let Some(Source::Generator { expr, .. }) = clause_source(written, &var) {
        let int = |v: &crate::ast::Value| match v {
            crate::ast::Value::U64(n) => Some(i128::from(*n)),
            crate::ast::Value::I64(n) => Some(i128::from(*n)),
            _ => None,
        };
        reason = Some("it evaluated to no values when the program was built".to_string());
        if let Some(range) = crate::iteration::comprehension::eval::range_at_build(expr, scope)
            && let (Some(start), Some(end)) = (int(&range.start), int(&range.end))
        {
            let step = match &range.step {
                Some(v) => int(v),
                None => Some(1),
            };
            if let Some(step) = step {
                let mut why = crate::iteration::comprehension::validate::empty_range_reason(
                    start,
                    end,
                    step,
                    range.inclusive,
                );
                if let Some(because) = wraps
                    .iter()
                    .find(|w| w.var == var)
                    .and_then(|w| w.because())
                {
                    why.push_str(", because ");
                    why.push_str(&because);
                }
                reason = Some(why);
            }
        }
    }
    ValidationWarning::EmptySource {
        var,
        source,
        reason,
    }
}

/// The source of the clause `var` binds in `c`, as written.
fn clause_source<'a>(c: &'a Comprehension, var: &str) -> Option<&'a Source> {
    match c {
        Comprehension::Clause { name, source } => (name == var).then_some(source),
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            children.iter().find_map(|child| clause_source(child, var))
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            clause_source(child, var)
        }
    }
}

/// Type each element name of a comprehension from its source, per
/// for_traversal.md §3.3. `probe` types a generator call expression the way the
/// enclosing compiler would. `reference` gives the element type of a
/// source that is one name of the enclosing scope, written bare or as
/// a whole placeholder, or the wire of a projection that is the whole
/// source ([`reference_element`]), and `None` for a name the scope does
/// not have or whose values are typed at run time.
///
/// A source that names an element an earlier clause of the same
/// comprehension binds (`for p in xs, q in p`, `q in 0..{p}`) reads that
/// element's value in each tuple, not a wire of the enclosing scope, so
/// it is typed from the earlier element's type, as a source naming a
/// wire of that type is ([`reference_element`], or the type itself
/// where that leaves it to the probe), whatever `reference` and `probe`
/// say of the name.
pub fn element_types(
    comprehension: &Comprehension,
    probe: &mut dyn FnMut(&str) -> Result<PortType, String>,
    reference: &dyn Fn(&str) -> Option<PortType>,
) -> Result<Vec<(String, PortType)>, String> {
    let mut out = Vec::new();
    collect_element_types(comprehension, probe, reference, &mut out)?;
    Ok(out)
}

/// The type of each value a source yields when the source is a
/// reference to a wire of type `ty` (comprehension_forms.md §3.1.2): a
/// scalar is itself, a float vector's lanes are `f64`, an integer
/// vector's are `i64`, and a list of strings' elements are `str`. A `json` wire yields the elements of an array,
/// each a `json` value, or the value whole, so its element is `json`.
/// A string yields its tokens, each typed as it is read, a number as a
/// number and a word as a string, so its element is `dyn`
/// ([input_variance.md]): the slot takes whatever a token is, and a
/// reader of another type converts; a `dyn` wire's values are typed as
/// they are read for the same reason. `None` for the other types,
/// which keep the probe's answer.
pub fn reference_element(ty: PortType) -> Option<PortType> {
    match ty {
        PortType::U64
        | PortType::I64
        | PortType::U128
        | PortType::I128
        | PortType::F64
        | PortType::Bool
        | PortType::Json
        | PortType::Dyn => Some(ty),
        PortType::VecF32 | PortType::VecF64 | PortType::VecF16 => Some(PortType::F64),
        PortType::VecI8 | PortType::VecI16 | PortType::VecI32 | PortType::VecI64 => {
            Some(PortType::I64)
        }
        PortType::VecU64 => Some(PortType::U64),
        PortType::VecBool => Some(PortType::Bool),
        PortType::VecStr => Some(PortType::Str),
        PortType::Str => Some(PortType::Dyn),
        _ => None,
    }
}

/// The type of each value a source naming the element `name` yields,
/// where an earlier clause of the comprehension binds `name` with the
/// element type `ty`: what a source naming a wire of type `ty` yields
/// ([`reference_element`]), so an `i64` element yields itself and a
/// string's yields its tokens, and `ty` itself for a type
/// [`reference_element`] leaves to the probe, such as `ext`, as the
/// probe types a wire of that type. `None` where no earlier clause
/// binds `name`.
fn earlier_element(earlier: &[(String, PortType)], name: &str) -> Option<PortType> {
    let (_, ty) = earlier.iter().find(|(e, _)| e == name)?;
    Some(reference_element(*ty).unwrap_or(*ty))
}

/// Whether `text` is one identifier.
pub(super) fn is_plain_name(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn collect_element_types(
    c: &Comprehension,
    probe: &mut dyn FnMut(&str) -> Result<PortType, String>,
    reference: &dyn Fn(&str) -> Option<PortType>,
    out: &mut Vec<(String, PortType)>,
) -> Result<(), String> {
    match c {
        Comprehension::Clause { name, source } => {
            if out.iter().any(|(n, _)| n == name) {
                return Ok(());
            }
            let earlier: &[(String, PortType)] = out;
            let reference = |n: &str| earlier_element(earlier, n).or_else(|| reference(n));
            let mut probe = |expr: &str| match earlier.iter().find(|(e, _)| e == expr.trim()) {
                Some((_, ty)) => Ok(*ty),
                None => probe(expr),
            };
            let ty = source_type(name, source, &mut probe, &reference)?;
            out.push((name.clone(), ty));
            Ok(())
        }
        Comprehension::Cartesian { children } | Comprehension::Zip { children, .. } => {
            for child in children {
                collect_element_types(child, probe, reference, out)?;
            }
            Ok(())
        }
        Comprehension::Union { children } => {
            // Union children share one tuple shape; the first child's
            // types stand for all of them.
            if let Some(first) = children.first() {
                collect_element_types(first, probe, reference, out)?;
            }
            Ok(())
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            collect_element_types(child, probe, reference, out)
        }
    }
}

fn source_type(
    name: &str,
    source: &Source,
    probe: &mut dyn FnMut(&str) -> Result<PortType, String>,
    reference: &dyn Fn(&str) -> Option<PortType>,
) -> Result<PortType, String> {
    match source {
        // A literal list's element is the one kind its values take by
        // the operator families (`LiteralValue::list_kind`): `-1, 2` is
        // `i64`, `1, 2.5` is `f64`, and a string beside a number is
        // refused.
        Source::Literal { values } => match LiteralValue::list_kind(values) {
            Ok(Some(kind)) => Ok(literal_kind_type(kind)),
            Ok(None) => Err(format!("element '{name}': literal list is empty")),
            Err(e) => Err(format!("element '{name}': {e}")),
        },
        Source::IntRange { .. } => Ok(source
            .int_range_kind()
            .map(literal_kind_type)
            .unwrap_or(PortType::U64)),
        Source::ContinuousInterval { .. } | Source::Distribution { .. } => Ok(PortType::F64),
        // A placeholder that is the whole source reads what the bare
        // name reads (comprehension_forms.md §3.1.5), so it has the
        // type the name's wire gives its values. A composed name and a
        // name the scope does not have yet are read when the traversal
        // opens, so their values' types are not known here: the
        // element is `dyn`, as a string's is.
        Source::WorkloadParamList { name: source, .. } => Ok(Some(source.trim())
            .filter(|n| is_plain_name(n))
            .and_then(reference)
            .unwrap_or(PortType::Dyn)),
        Source::Generator { expr, .. } => {
            let head = expr.trim();
            if head.starts_with("partitions(") || head.starts_with("subdivide(") {
                return Ok(PortType::Ext);
            }
            // A projection that is the whole source reads its wire: a
            // cursor's `partitions` yields its partitions, and any
            // other projection is typed as a reference to its wire is.
            if let Some(projection) = source.projection() {
                if projection.path == "partitions" {
                    return Ok(PortType::Ext);
                }
                return Ok(reference(&projection.wire()).unwrap_or(PortType::Dyn));
            }
            // A named generator's values have its own type, whatever
            // its arguments (comprehension_forms.md §3.1.3).
            if let Some(g) = crate::iteration::comprehension::eval::NamedGenerator::of_call(head) {
                return Ok(if g.yields_integers() {
                    PortType::U64
                } else {
                    PortType::F64
                });
            }
            // A bare name is a reference, typed by its wire.
            if is_plain_name(head)
                && let Some(ty) = reference(head)
            {
                return Ok(ty);
            }
            // A bracketed list binds each element whole, and a set
            // operator yields its lists' elements: typed from what each
            // element or list is.
            if let Some(ty) = list_form_type(name, head, probe, reference)? {
                return Ok(ty);
            }
            // A placeholder that is a whole operand reads the value of
            // the name it holds, which is typed as the bare name is.
            let typed = crate::kernel::interp::unbrace_operands(head);
            // A range with computed bounds is evaluated at run time, by
            // the operator families of its bounds and step: any float
            // makes every value a float, a signed integer makes the
            // values `i64`, and they are `u64` otherwise.
            if let Some(spans) = polydat_grammar::comprehension::source::range_operand_spans(&typed)
            {
                let mut signed = false;
                for part in spans.into_iter().map(|span| &typed[span]) {
                    // A bound that is one name reads that name's wire.
                    let ty = match Some(part.trim()).filter(|p| is_plain_name(p)) {
                        Some(n) => reference(n).map_or_else(|| probe(n), Ok),
                        None => probe(part),
                    }
                    .map_err(|e| {
                        format!("element '{name}': cannot type the range bound `{part}`: {e}")
                    })?;
                    match ty {
                        PortType::F64 | PortType::F32 | PortType::F16 => {
                            return Ok(PortType::F64);
                        }
                        PortType::I64 | PortType::I32 | PortType::I16 | PortType::I8 => {
                            signed = true;
                        }
                        _ => {}
                    }
                }
                return Ok(if signed { PortType::I64 } else { PortType::U64 });
            }
            // Any other expression yields what its value yields, as a
            // wire of its type does: a list's elements (`vec_slice(xs,
            // 1, 3)`, `p.center[0..2]`), a scalar itself, a string's
            // tokens; a type the reference leaves alone keeps the
            // probe's answer.
            probe(&typed)
                .map(|ty| reference_element(ty).unwrap_or(ty))
                .map_err(|e| format!("element '{name}': cannot type generator `{head}`: {e}"))
        }
    }
}

/// The element type of a list form of source (for_traversal.md §3.3),
/// `None` for any other text:
///
/// - a bracketed list, `[{f}, 1.0]` or `[xs…, 3]`: each element is
///   bound whole, typed as the expression it is (a name, bare or a whole
///   placeholder, as the wire it reads), and a spread element `xs…`
///   yields its source's elements;
/// - a set operator over lists (`concat`, `interleave`, `unique`,
///   `intersect`, `subtract` over every argument; `reverse`, `take`,
///   `skip` and `cycle` over the first): each list typed as the source
///   it is.
///
/// The element is the one type every part has, and `dyn` when they
/// differ, since the values are known only when the traversal opens
/// and a `dyn` slot takes each as it is.
fn list_form_type(
    name: &str,
    text: &str,
    probe: &mut dyn FnMut(&str) -> Result<PortType, String>,
    reference: &dyn Fn(&str) -> Option<PortType>,
) -> Result<Option<PortType>, String> {
    use polydat_grammar::comprehension::scan::scan;
    use polydat_grammar::comprehension::spec::parse_source;
    let text = text.trim();
    let source_of = |part: &str,
                     probe: &mut dyn FnMut(&str) -> Result<PortType, String>|
     -> Result<PortType, String> {
        let source =
            parse_source(part).map_err(|e| format!("element '{name}': source `{part}`: {e}"))?;
        source_type(name, &source, probe, reference)
    };
    let mut types = Vec::new();
    if text.ends_with(']') && scan(text).is_one_group('[') {
        for element in scan(&text[1..text.len() - 1]).split_top_level(',') {
            let element = element.trim();
            if element.is_empty() {
                continue;
            }
            let spread = element
                .strip_suffix('…')
                .or_else(|| element.strip_suffix("..."));
            types.push(match spread {
                Some(list) => source_of(list.trim(), probe)?,
                None => match parse_source(element) {
                    // A literal element is its literal's type.
                    Ok(Source::Literal { values }) if values.len() == 1 => {
                        match LiteralValue::list_kind(&values) {
                            Ok(Some(kind)) => literal_kind_type(kind),
                            _ => PortType::Dyn,
                        }
                    }
                    _ => {
                        let expr = crate::kernel::interp::unbrace_operands(element);
                        probe(expr.trim()).map_err(|e| {
                            format!(
                                "element '{name}': cannot type the list element `{element}`: {e}"
                            )
                        })?
                    }
                },
            });
        }
    } else {
        let Some(open) = text.find('(') else {
            return Ok(None);
        };
        let all = match text[..open].trim() {
            "concat" | "interleave" | "unique" | "intersect" | "subtract" => true,
            "reverse" | "take" | "skip" | "cycle" => false,
            _ => return Ok(None),
        };
        if !text.ends_with(')') || !scan(&text[open..]).is_one_group('(') {
            return Ok(None);
        }
        let args = scan(&text[open + 1..text.len() - 1]).split_top_level(',');
        let lists = if all {
            &args[..]
        } else {
            &args[..args.len().min(1)]
        };
        for list in lists {
            types.push(source_of(list.trim(), probe)?);
        }
    }
    Ok(Some(match types.split_first() {
        Some((first, rest)) if rest.iter().all(|t| t == first) => *first,
        _ => PortType::Dyn,
    }))
}

/// The port type of a literal source's kind.
fn literal_kind_type(kind: polydat_grammar::comprehension::source::LiteralKind) -> PortType {
    use polydat_grammar::comprehension::source::LiteralKind;
    match kind {
        LiteralKind::U64 => PortType::U64,
        LiteralKind::I64 => PortType::I64,
        LiteralKind::F64 => PortType::F64,
        LiteralKind::Str => PortType::Str,
        LiteralKind::Bool => PortType::Bool,
        LiteralKind::Json => PortType::Json,
    }
}

/// Visit every expression of `body` a binding, a tile's hole or branch
/// condition, or a nested traversal's body holds, in statement order.
fn visit_body_exprs(body: &[Statement], visit: &mut dyn FnMut(&Expr)) {
    fn pieces(ps: &[super::ast::TilePiece], visit: &mut dyn FnMut(&Expr)) {
        use super::ast::TilePiece;
        for p in ps {
            match p {
                TilePiece::Hole(h) => visit(&h.expr),
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    ..
                } => {
                    visit(cond);
                    pieces(then, visit);
                    if let Some(o) = otherwise {
                        pieces(o, visit);
                    }
                }
                TilePiece::Static(_) | TilePiece::Projection { .. } => {}
            }
        }
    }
    for stmt in body {
        match stmt {
            Statement::Binding(b) => visit(&b.value),
            Statement::Tile(t) => pieces(&t.pieces, visit),
            Statement::For(f) => visit_body_exprs(&f.body, visit),
            _ => {}
        }
    }
}

/// The names the body of `f` reads bare, as whole values, in its
/// bindings, its tiles' holes and branch conditions and its nested
/// traversals' bodies, and does not declare itself: the ones
/// [`child_file`] looks for whole in the scope around it. The base of a
/// member read (`p` of `p.day`) is not among them.
pub(super) fn bare_outer_names(f: &ForStmt, elements: &[(String, PortType)]) -> BTreeSet<String> {
    let declared = body_declared(&f.body, elements);
    let mut read = BTreeSet::new();
    visit_body_exprs(&f.body, &mut |e| {
        super::compile::Compiler::bare_names(e, &mut read)
    });
    read.retain(|n| !declared.contains(n));
    read
}

/// The dotted reads (`p.day`, `rows.partitions`) the body of `f` makes,
/// in the same places as [`bare_outer_names`], of a name it does not
/// declare itself.
pub(super) fn outer_dotted_reads(
    f: &ForStmt,
    elements: &[(String, PortType)],
) -> Vec<super::refs::ProjectionRef> {
    let declared = body_declared(&f.body, elements);
    let mut read = Vec::new();
    visit_body_exprs(&f.body, &mut |e| {
        super::refs::collect_projection_refs(e, &mut read)
    });
    body_source_projections(&f.body, &mut read);
    read.retain(|r| !declared.contains(&r.base));
    read
}

/// The projections the comprehensions of `body` read in their sources,
/// whole (`k in p.xs`) and inside a source's expression (`p.xs[1..]`),
/// at any depth: a nested `for` statement's source and those of its
/// body, a `for` expression's (a producer, a `fold`'s source) wherever
/// an expression holds one, and a tile's `@for`.
fn body_source_projections(body: &[Statement], out: &mut Vec<ProjectionRef>) {
    // Each at the source it is written in, which the comprehension's
    // text does not place.
    fn of_source(source: &ForSource, out: &mut Vec<ProjectionRef>) {
        if let ForSourceKind::Comprehension(c) = &source.kind {
            out.extend(
                c.source_projections()
                    .into_iter()
                    .chain(c.inner_projections())
                    .map(|p| ProjectionRef {
                        span: source.span,
                        ..p
                    }),
            );
        }
    }
    fn of_expr(e: &Expr, out: &mut Vec<ProjectionRef>) {
        match e {
            Expr::For(source) => of_source(source, out),
            Expr::Call(call) => {
                for arg in &call.args {
                    let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                    of_expr(e, out);
                }
            }
            Expr::BinOp(l, _, r) => {
                of_expr(l, out);
                of_expr(r, out);
            }
            Expr::UnaryNeg(e, _)
            | Expr::UnaryBitNot(e, _)
            | Expr::Cast(e, _, _)
            | Expr::Member { base: e, .. } => of_expr(e, out),
            Expr::ArrayLit(items, _) => items.iter().for_each(|e| of_expr(e, out)),
            _ => {}
        }
    }
    fn of_pieces(pieces: &[super::ast::TilePiece], out: &mut Vec<ProjectionRef>) {
        use super::ast::TilePiece;
        for piece in pieces {
            match piece {
                TilePiece::Static(_) => {}
                TilePiece::Hole(h) => of_expr(&h.expr, out),
                TilePiece::Projection { source, body, .. } => {
                    of_source(source, out);
                    of_pieces(body, out);
                }
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    ..
                } => {
                    of_expr(cond, out);
                    of_pieces(then, out);
                    if let Some(o) = otherwise {
                        of_pieces(o, out);
                    }
                }
            }
        }
    }
    for stmt in body {
        match stmt {
            Statement::Binding(b) => of_expr(&b.value, out),
            Statement::Tile(t) => of_pieces(&t.pieces, out),
            Statement::For(f) => {
                of_source(&f.source, out);
                body_source_projections(&f.body, out);
            }
            _ => {}
        }
    }
}

/// The wires of the projections `body` reads at any depth beyond its
/// own expressions ([`outer_projection_wires`]): those the
/// comprehensions of `body` read in their sources
/// ([`body_source_projections`]), whole (`k in p.xs`) and inside a
/// source's expression (`p.xs[1..]`), and those the holes and branch
/// conditions of a tile's `@for` bodies read. A module built under a
/// parent reads them of the parent, as a `for` body's or a tile
/// projection body's cascade reads them of the module.
pub(super) fn nested_projection_wires(body: &[Statement]) -> Vec<String> {
    fn of_pieces(pieces: &[super::ast::TilePiece], within: bool, out: &mut Vec<ProjectionRef>) {
        use super::ast::TilePiece;
        for piece in pieces {
            match piece {
                TilePiece::Static(_) => {}
                TilePiece::Hole(h) => {
                    if within {
                        collect_projection_refs(&h.expr, out);
                    }
                }
                TilePiece::Projection { body, .. } => of_pieces(body, true, out),
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    ..
                } => {
                    if within {
                        collect_projection_refs(cond, out);
                    }
                    of_pieces(then, within, out);
                    if let Some(o) = otherwise {
                        of_pieces(o, within, out);
                    }
                }
            }
        }
    }
    fn of_statements(body: &[Statement], out: &mut Vec<ProjectionRef>) {
        for stmt in body {
            match stmt {
                Statement::Tile(t) => of_pieces(&t.pieces, false, out),
                Statement::For(f) => of_statements(&f.body, out),
                _ => {}
            }
        }
    }
    let mut read = Vec::new();
    body_source_projections(body, &mut read);
    of_statements(body, &mut read);
    read.iter().map(ProjectionRef::wire).collect()
}

/// The names `body` reads bare, as whole values, in its bindings, its
/// tiles' holes and branch conditions and its nested traversals' bodies
/// ([`super::compile::Compiler::bare_names`]): a record among them is
/// read whole (`c := b`, `step(b, x)`), where the base of a member read
/// (`b` of `b.lo`) reads one member.
pub(super) fn bare_reads(body: &[Statement]) -> BTreeSet<String> {
    let mut read = BTreeSet::new();
    visit_body_exprs(body, &mut |e| {
        super::compile::Compiler::bare_names(e, &mut read)
    });
    read
}

/// Names a body declares itself, so they are not cascaded from the
/// parent: binding targets, element names, declared inputs and externs,
/// module names, and cursors with their projection sources.
pub(super) fn body_declared(
    body: &[Statement],
    elements: &[(String, PortType)],
) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = elements.iter().map(|(n, _)| n.clone()).collect();
    names.insert("cycle".to_string());
    for stmt in body {
        match stmt {
            Statement::Binding(b) => names.extend(b.targets.iter().cloned()),
            Statement::InputDecl(d) => {
                names.insert(d.name.clone());
            }
            Statement::ExternPort(p) => {
                names.insert(p.name.clone());
            }
            Statement::ModuleDef(m) => {
                names.insert(m.name.clone());
            }
            Statement::Cursor(c) => {
                names.insert(c.name.clone());
            }
            Statement::Pragma { .. } | Statement::TypeDef(_) => {}
            Statement::For(f) => {
                // A nested traversal's own elements are its business,
                // but a producer it binds is visible after it.
                let _ = f;
            }
            Statement::Tile(t) => {
                names.insert(t.name.clone());
            }
        }
    }
    names
}

/// `{name}` placeholders in comprehension text.
pub(super) fn placeholder_names(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            let start = i + 1;
            let mut j = start;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            if j > start && chars.get(j) == Some(&'}') {
                out.push(chars[start..j].iter().collect());
                i = j;
            }
        }
        i += 1;
    }
    out
}

/// A composed name in comprehension text (`{a_{b}}`,
/// comprehension_forms.md §3.1.5): a placeholder holding placeholders.
pub(super) struct ComposedName {
    /// The text between its outer braces, `a_{b}`.
    pub(super) text: String,
    /// The literal text around the placeholders directly inside it:
    /// `["a_", ""]` for `{a_{b}}`, `["t_", "_", "_vals"]` for
    /// `{t_{a}_{b}_vals}`.
    parts: Vec<String>,
}

impl ComposedName {
    /// Whether this composition can spell `name`: its parts in order,
    /// with something between each two.
    pub(super) fn spells(&self, name: &str) -> bool {
        let (Some(first), Some(last)) = (self.parts.first(), self.parts.last()) else {
            return false;
        };
        if !name.starts_with(first.as_str()) || name.len() < first.len() + last.len() {
            return false;
        }
        let mut rest = &name[first.len()..];
        for part in &self.parts[1..self.parts.len() - 1] {
            match rest.find(part.as_str()) {
                Some(at) => rest = &rest[at + part.len()..],
                None => return false,
            }
        }
        rest.len() >= last.len() && rest.ends_with(last.as_str())
    }
}

/// The composed names in `text`, outermost first.
pub(super) fn composed_names(text: &str) -> Vec<ComposedName> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '{' {
            i += 1;
            continue;
        }
        let (mut depth, mut j) = (0usize, i);
        let mut parts = vec![String::new()];
        while j < chars.len() {
            match chars[j] {
                '{' => {
                    depth += 1;
                    if depth == 2 {
                        parts.push(String::new());
                    }
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                c if depth == 1 => parts.last_mut().expect("a part").push(c),
                _ => {}
            }
            j += 1;
        }
        if parts.len() > 1 && j < chars.len() {
            out.push(ComposedName {
                text: chars[i + 1..j].iter().collect(),
                parts,
            });
        }
        i = j + 1;
    }
    out
}

/// The names of a scope that the composed names of `c`'s sources read
/// (polytile.md §5.4, comprehension_forms.md §3.1.5): each leaf the
/// scope has (`has`) that is not an element of `c`, and every name of
/// `scope` a composition can spell, which the comprehension reads by
/// name once its leaves are bound, as a `for` captures them when its
/// traversal opens. Empty when no source is composed. A compiler-internal
/// `__` name is never spelled.
pub(super) fn composed_reads<'a>(
    c: &crate::iteration::comprehension::Comprehension,
    scope: impl Iterator<Item = &'a str>,
    has: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    use crate::iteration::comprehension::Comprehension as K;
    fn sources(c: &K, out: &mut Vec<String>) {
        match c {
            K::Clause {
                source: Source::WorkloadParamList { name, .. },
                ..
            } => out.push(format!("{{{name}}}")),
            K::Clause {
                source: Source::Generator { expr, .. },
                ..
            } => out.push(expr.clone()),
            K::Clause { .. } => {}
            K::Cartesian { children } | K::Zip { children, .. } | K::Union { children } => {
                children.iter().for_each(|ch| sources(ch, out))
            }
            K::Filter { child, .. } | K::Order { child, .. } => sources(child, out),
        }
    }
    let mut texts = Vec::new();
    sources(c, &mut texts);
    let composed: Vec<ComposedName> = texts.iter().flat_map(|t| composed_names(t)).collect();
    if composed.is_empty() {
        return Vec::new();
    }
    let elements = c.coordinate_names();
    let mut out: Vec<String> = Vec::new();
    for name in &composed {
        for leaf in placeholder_names(&format!("{{{}}}", name.text)) {
            if !elements.contains(&leaf) && has(&leaf) {
                out.push(leaf);
            }
        }
    }
    for wire in scope.filter(|n| !n.starts_with("__")) {
        if composed.iter().any(|n| n.spells(wire)) && has(wire) {
            out.push(wire.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Wires a tile's holes and branch conditions reference.
fn tile_references(pieces: &[super::ast::TilePiece], out: &mut BTreeSet<String>) {
    use super::ast::TilePiece;
    use super::refs::collect_expr_refs;
    for piece in pieces {
        match piece {
            TilePiece::Static(_) => {}
            TilePiece::Hole(h) => collect_expr_refs(&h.expr, out),
            TilePiece::Projection { source, body, .. } => {
                source_reads(source, out);
                tile_references(body, out);
            }
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                collect_expr_refs(cond, out);
                tile_references(then, out);
                if let Some(o) = otherwise {
                    tile_references(o, out);
                }
            }
        }
    }
}

/// The names a comprehension written in a body reads and does not bind,
/// which the body's scope supplies when the comprehension is evaluated
/// there: a nested `for` statement's, a tile projection's, and a
/// producer's or a `fold`'s source, and a derivation's `where`s. A
/// projection among them is cascaded by its wire
/// ([`outer_projections`]), not by this name.
fn source_reads(source: &ForSource, out: &mut BTreeSet<String>) {
    match &source.kind {
        ForSourceKind::Comprehension(c) => {
            let wires: BTreeSet<String> = c
                .source_projections()
                .iter()
                .map(ProjectionRef::wire)
                .collect();
            out.extend(
                crate::iteration::comprehension::outer_reads(c)
                    .into_iter()
                    .filter(|r| !r.bare && !wires.contains(&r.name))
                    .map(|r| r.name),
            );
        }
        // A derivation's `where`s read the names their elements are,
        // which its producer's tuples bind, and any other name of the
        // scope it is evaluated in; each is read here, and a tuple's own
        // element is read from the tuple first.
        ForSourceKind::Derived { modifiers, .. } => {
            for modifier in modifiers {
                if let polydat_grammar::comprehension::spec::Modifier::Where(predicate) = modifier {
                    out.extend(
                        polydat_grammar::comprehension::predicate::predicate_reads(predicate)
                            .elements,
                    );
                }
            }
        }
        ForSourceKind::Producer(_) => {}
    }
}

/// [`source_reads`] of every comprehension `expr` holds, a producer's
/// value or a call's argument (`fold(for k in 0..b, step, 0)`), at any
/// depth of calls and operators.
fn expression_source_reads(expr: &Expr, out: &mut BTreeSet<String>) {
    match expr {
        Expr::For(source) => source_reads(source, out),
        Expr::Call(call) => {
            for arg in &call.args {
                let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                expression_source_reads(e, out);
            }
        }
        Expr::BinOp(l, _, r) => {
            expression_source_reads(l, out);
            expression_source_reads(r, out);
        }
        Expr::UnaryNeg(e, _)
        | Expr::UnaryBitNot(e, _)
        | Expr::Cast(e, _, _)
        | Expr::Member { base: e, .. } => expression_source_reads(e, out),
        Expr::ArrayLit(items, _) => items.iter().for_each(|e| expression_source_reads(e, out)),
        _ => {}
    }
}

/// Names a body references, gathered from binding expressions, cursor
/// constructors and `over` clauses, extern defaults, nested `for`
/// statements, and tiles. A nested statement contributes its body's outer
/// references and the names its own sources and predicates read and do
/// not bind, so the cascade reaches through every level and a nested
/// traversal finds what it reads in the body it opens from; so do a
/// producer, a `fold`'s source and a tile's projection written in the
/// body ([`source_reads`]), which are evaluated in it.
fn body_references(body: &[Statement], out: &mut BTreeSet<String>) {
    use super::refs::collect_expr_refs;
    for stmt in body {
        match stmt {
            Statement::Binding(b) => {
                collect_expr_refs(&b.value, out);
                expression_source_reads(&b.value, out);
            }
            Statement::ExternPort(p) => {
                if let Some(d) = &p.default {
                    collect_expr_refs(d, out);
                }
            }
            Statement::Cursor(c) => {
                collect_expr_refs(&c.constructor, out);
                if let Some(over) = &c.over {
                    collect_expr_refs(over, out);
                }
            }
            Statement::For(f) => {
                let mut inner = BTreeSet::new();
                body_references(&f.body, &mut inner);
                let own = body_declared(&f.body, &[]);
                let elems: BTreeSet<String> = f.source.element_names().into_iter().collect();
                for n in inner {
                    if !own.contains(&n) && !elems.contains(&n) {
                        out.insert(n);
                    }
                }
                // The nested traversal opens in this body, so the names
                // its sources and predicates read and do not bind are
                // read here.
                source_reads(&f.source, out);
            }
            Statement::Tile(t) => tile_references(&t.pieces, out),
            Statement::InputDecl(_)
            | Statement::ModuleDef(_)
            | Statement::Pragma { .. }
            | Statement::TypeDef(_) => {}
        }
    }
}

/// The names `body` reads from the scope it is built under, the names
/// its comprehensions read among them ([`body_references`]): a
/// producer's, a `fold`'s, a `for` statement's and a tile projection's
/// sources and predicates, at any depth, and every name of `scope` that
/// a composed name among them can spell (comprehension_forms.md
/// §3.1.5). A module built under a parent reads these from the parent as
/// it reads the names its bindings read.
pub(super) fn scope_reads<'a>(
    body: &[Statement],
    scope: impl Iterator<Item = &'a str>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    body_references(body, &mut out);
    let mut texts = Vec::new();
    body_source_texts(body, &mut texts);
    let composed: Vec<ComposedName> = texts.iter().flat_map(|t| composed_names(t)).collect();
    if !composed.is_empty() {
        out.extend(
            scope
                .filter(|n| !n.starts_with("__") && composed.iter().any(|c| c.spells(n)))
                .map(str::to_string),
        );
    }
    out
}

/// The text of every comprehension source a body holds, at any depth: a
/// producer's and a `fold`'s in a binding, a nested `for` statement's
/// and its body's, and a tile projection's and its body's. A composed
/// name among them reads the wires it can spell from the scope the body
/// opens in ([`child_file`]).
fn body_source_texts(body: &[Statement], out: &mut Vec<String>) {
    fn expression(expr: &Expr, out: &mut Vec<String>) {
        match expr {
            Expr::For(source) => out.push(source.to_text()),
            Expr::Call(call) => {
                for arg in &call.args {
                    let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                    expression(e, out);
                }
            }
            Expr::BinOp(l, _, r) => {
                expression(l, out);
                expression(r, out);
            }
            Expr::UnaryNeg(e, _)
            | Expr::UnaryBitNot(e, _)
            | Expr::Cast(e, _, _)
            | Expr::Member { base: e, .. } => expression(e, out),
            Expr::ArrayLit(items, _) => items.iter().for_each(|e| expression(e, out)),
            _ => {}
        }
    }
    fn pieces(ps: &[super::ast::TilePiece], out: &mut Vec<String>) {
        use super::ast::TilePiece;
        for piece in ps {
            match piece {
                TilePiece::Static(_) | TilePiece::Hole(_) => {}
                TilePiece::Projection { source, body, .. } => {
                    out.push(source.to_text());
                    pieces(body, out);
                }
                TilePiece::Branch {
                    then, otherwise, ..
                } => {
                    pieces(then, out);
                    if let Some(o) = otherwise {
                        pieces(o, out);
                    }
                }
            }
        }
    }
    for stmt in body {
        match stmt {
            Statement::Binding(b) => expression(&b.value, out),
            Statement::For(f) => {
                out.push(f.source.to_text());
                body_source_texts(&f.body, out);
            }
            Statement::Tile(t) => pieces(&t.pieces, out),
            _ => {}
        }
    }
}

/// The projections a tile's holes and branch conditions read, outside
/// its `@for` projections, whose bodies are scopes of their own.
fn tile_projections(pieces: &[super::ast::TilePiece], out: &mut Vec<ProjectionRef>) {
    use super::ast::TilePiece;
    for piece in pieces {
        match piece {
            TilePiece::Static(_) | TilePiece::Projection { .. } => {}
            TilePiece::Hole(h) => collect_projection_refs(&h.expr, out),
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                collect_projection_refs(cond, out);
                tile_projections(then, out);
                if let Some(o) = otherwise {
                    tile_projections(o, out);
                }
            }
        }
    }
}

/// Every projection (`rows.partitions`, `q.cursor.idx`) the expressions
/// of `statements` read in their own scope, in source order: binding
/// values, extern defaults, cursor constructors and `over` clauses, and
/// tile holes. A `for` body, a module body and a tile's `@for` body are
/// scopes of their own and contribute none.
fn expression_projections(statements: &[Statement]) -> Vec<ProjectionRef> {
    let mut out = Vec::new();
    for stmt in statements {
        match stmt {
            Statement::Binding(b) => collect_projection_refs(&b.value, &mut out),
            Statement::ExternPort(p) => {
                if let Some(d) = &p.default {
                    collect_projection_refs(d, &mut out);
                }
            }
            Statement::Cursor(c) => {
                collect_projection_refs(&c.constructor, &mut out);
                if let Some(over) = &c.over {
                    collect_projection_refs(over, &mut out);
                }
            }
            Statement::Tile(t) => tile_projections(&t.pieces, &mut out),
            Statement::For(_)
            | Statement::InputDecl(_)
            | Statement::ModuleDef(_)
            | Statement::Pragma { .. }
            | Statement::TypeDef(_) => {}
        }
    }
    out
}

/// The projections a `for` source reads as whole sources.
fn source_projections(source: &ForSource) -> Vec<ProjectionRef> {
    match &source.kind {
        ForSourceKind::Comprehension(c) => c.source_projections(),
        ForSourceKind::Producer(_) | ForSourceKind::Derived { .. } => Vec::new(),
    }
}

/// The projections a tile's `@for` projections read as whole sources,
/// at any depth of its pieces.
fn tile_source_projections(pieces: &[super::ast::TilePiece], out: &mut Vec<ProjectionRef>) {
    use super::ast::TilePiece;
    for piece in pieces {
        match piece {
            TilePiece::Static(_) | TilePiece::Hole(_) => {}
            TilePiece::Projection { source, body, .. } => {
                out.extend(source_projections(source));
                tile_source_projections(body, out);
            }
            TilePiece::Branch {
                then, otherwise, ..
            } => {
                tile_source_projections(then, out);
                if let Some(o) = otherwise {
                    tile_source_projections(o, out);
                }
            }
        }
    }
}

/// The projections the `for` forms of `statements` read from the scope
/// the statements are written in: the whole-projection sources of its
/// `for` statements, producer bindings and tile projections, each
/// evaluated in this scope, and what each `for` body reads from outside
/// itself ([`outer_projections`]).
fn for_form_projections(statements: &[Statement]) -> Vec<ProjectionRef> {
    let mut out = Vec::new();
    for stmt in statements {
        match stmt {
            Statement::For(f) => {
                out.extend(source_projections(&f.source));
                let elements: Vec<(String, PortType)> = f
                    .source
                    .element_names()
                    .into_iter()
                    .map(|n| (n, PortType::Dyn))
                    .collect();
                out.extend(outer_projections(
                    &f.body,
                    &body_declared(&f.body, &elements),
                ));
            }
            Statement::Binding(b) => {
                if let Expr::For(source) = &b.value {
                    out.extend(source_projections(source));
                }
            }
            Statement::Tile(t) => tile_source_projections(&t.pieces, &mut out),
            Statement::ExternPort(_)
            | Statement::Cursor(_)
            | Statement::InputDecl(_)
            | Statement::ModuleDef(_)
            | Statement::Pragma { .. }
            | Statement::TypeDef(_) => {}
        }
    }
    out
}

/// The projections a body reads from the scope around it: those its own
/// expressions and `for` forms read whose base name the body does not
/// declare. `declared` is the body's own names ([`body_declared`]), so a
/// projection of a cursor the body declares is the body's own wire.
fn outer_projections(body: &[Statement], declared: &BTreeSet<String>) -> Vec<ProjectionRef> {
    expression_projections(body)
        .into_iter()
        .chain(for_form_projections(body))
        .filter(|p| !declared.contains(&p.base))
        .collect()
}

/// The wires of the projections `body` reads from the scope around it
/// ([`outer_projections`]), in source order: what a `for` body
/// ([`child_file`]) and a module built under a parent
/// ([`EnclosingScope::cascade`](super::enclosing::EnclosingScope::cascade))
/// each cascade from the enclosing scope, under the wire's name
/// (`q__ordinal` for `q.ordinal`), so the body reads an enclosing
/// cursor's projection as its own.
pub(super) fn outer_projection_wires(
    body: &[Statement],
    declared: &BTreeSet<String>,
) -> Vec<String> {
    outer_projections(body, declared)
        .iter()
        .map(ProjectionRef::wire)
        .collect()
}

/// The extern a body declares for a wire `name` of the scope around it,
/// typed `ty` as that scope has it: one of a `for` body's cascade
/// ([`child_file`]), or a name or projection a module body reads of its parent
/// ([`EnclosingScope::cascade`](super::enclosing::EnclosingScope::cascade)).
pub(super) fn cascade_extern(name: &str, ty: PortType, span: Span) -> Statement {
    Statement::ExternPort(ExternPort {
        name: name.to_string(),
        typ: ty.to_keyword().to_string(),
        default: None,
        span,
    })
}

/// The projection wires the `for` forms of a program read from its top
/// scope, at any depth ([`for_form_projections`]). The compiler keeps
/// each as an output of the program, so the traversal that reads it
/// finds it when it opens; a projection wire nothing reads is not part
/// of the program.
pub(super) fn projection_reads(statements: &[Statement]) -> BTreeSet<String> {
    for_form_projections(statements)
        .iter()
        .map(ProjectionRef::wire)
        .collect()
}

/// Build the child file for a traversal body: an implicit `cycle`
/// input, one extern per element, one cascade extern per outer wire
/// the body references and the parent exposes, then the body itself.
/// A projection of a name outside the body (`rows.partitions`) is such
/// a wire, cascaded under the name its levels flatten to. An outer
/// `const` whose value is known when the program is built (`known`
/// answers its expression, the parent's consts inlined) is not
/// cascaded: the body declares it as that `const`, so it is known when
/// the body is built too, and a constant parameter in the body takes it.
/// A composed name a comprehension of the body reads cascades every name
/// of `scope`, the names of the scope the traversal opens in, that it can
/// spell. Returns the file and the cascade list.
pub fn child_file(
    f: &ForStmt,
    comprehension: &Comprehension,
    elements: &[(String, PortType)],
    type_of: &dyn Fn(&str) -> Option<PortType>,
    known: &dyn Fn(&str) -> Option<Expr>,
    scope: &[String],
) -> Result<(PolydatFile, Vec<(String, PortType)>), String> {
    // §7: a body may not declare a coordinate other than `cycle`.
    for stmt in &f.body {
        if let Statement::InputDecl(d) = stmt
            && d.name != "cycle"
        {
            return Err(format!(
                "`for {}` at {}: a traversal body cannot declare input '{}'; only `cycle` is a coordinate inside a body, and the comprehension supplies the rest",
                f.source.to_text(),
                f.span,
                d.name
            ));
        }
    }
    let declared = body_declared(&f.body, elements);
    let mut referenced = BTreeSet::new();
    body_references(&f.body, &mut referenced);
    // Outer wires the comprehension's own sources read also cascade, so
    // the tuple evaluation sees them.
    referenced.extend(comprehension.source_names_read());
    // A projection of a name outside the body cascades by its wire, so
    // the body reads an enclosing cursor's `partitions` as its own
    // expressions and nested traversals name it.
    referenced.extend(outer_projection_wires(&f.body, &declared));
    // A composed name a comprehension of the body reads (`{t_{n}}`) is
    // known only once its leaves are bound, so every name of the scope it
    // can spell cascades (comprehension_forms.md §3.1.5).
    let mut texts = Vec::new();
    body_source_texts(&f.body, &mut texts);
    let composed: Vec<ComposedName> = texts.iter().flat_map(|t| composed_names(t)).collect();
    if !composed.is_empty() {
        referenced.extend(
            scope
                .iter()
                .filter(|n| !n.starts_with("__") && composed.iter().any(|c| c.spells(n)))
                .cloned(),
        );
    }

    // A projection the comprehension reads of a name the body declares
    // again, as a body may declare a cursor its parent has, is the
    // parent's at open and the body's own inside it: it is not cascaded.
    let shadowed: BTreeSet<String> = comprehension
        .source_projections()
        .iter()
        .filter(|p| declared.contains(&p.base))
        .map(ProjectionRef::wire)
        .collect();

    let mut cascade = Vec::new();
    let mut constants = Vec::new();
    for name in referenced {
        if declared.contains(&name) || shadowed.contains(&name) {
            continue;
        }
        if let Some(value) = known(&name) {
            constants.push((name, value));
            continue;
        }
        let ty = type_of(&name);
        if let Some(ty) = ty {
            cascade.push((name, ty));
        }
        // Names the parent does not expose stay unresolved; the child
        // compile reports them as unknown wires with the body's spans.
    }

    let span = f.span;
    let mut statements = Vec::with_capacity(f.body.len() + elements.len() + cascade.len() + 1);
    if !f.body.iter().any(|s| matches!(s, Statement::InputDecl(_))) {
        statements.push(Statement::InputDecl(InputDecl {
            name: "cycle".into(),
            ty: Some("u64".into()),
            span,
        }));
    }
    for (name, ty) in elements {
        statements.push(Statement::ExternPort(ExternPort {
            name: name.clone(),
            typ: ty.to_keyword().to_string(),
            default: None,
            span,
        }));
    }
    for (name, ty) in &cascade {
        statements.push(cascade_extern(name, *ty, span));
    }
    for (name, value) in constants {
        statements.push(Statement::Binding(Binding {
            targets: vec![name],
            value,
            modifier: BindingModifier::CONST,
            type_annotation: None,
            span,
            author: BindingAuthor::Program,
        }));
    }
    statements.extend(f.body.iter().cloned());
    Ok((PolydatFile { statements }, cascade))
}

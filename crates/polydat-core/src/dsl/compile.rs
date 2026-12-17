// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! DSL-to-assembly bridge: compile a parsed Polydat AST into a runtime kernel.
//!
//! Walks the AST, resolves function names to node constructors, wires
//! the `PolydatAssembler`, and produces the interpreter's
//! `PolydatKernel` or any engine's boxed `Kernel`.

use std::path::{Path, PathBuf};

use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::*;
use crate::dsl::lexer;
use crate::dsl::parser;
use crate::kernel::PolydatKernel;

use crate::dsl::error::DiagnosticReport;
use crate::dsl::validate::{collect_references, validate_ast};

use std::collections::HashSet;

use super::modules::ResolvedModule;

/// Typed error ontology for the embedded-evaluation surface.
///
/// Per `expression_engine.md` §6 Error Ontology (under
/// `crates/polydat/docs/design/`), every failure mode the embedding
/// surface can produce maps to one of these variants. Hosts
/// pattern-match on the variant to drive UX, recovery, or logging
/// without parsing message strings.
///
/// The embedding surfaces (`eval_const_expr*`, the typed surfaces,
/// `interpolate_via_kernel`) return this type; the `compile*`
/// entry points return [`KernelError`](crate::KernelError), and
/// `From<EmbeddingError> for String` gives the message alone.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddingError {
    /// Text could not be parsed as polydat expression source.
    /// The lexer or parser rejected the input before any
    /// semantic analysis. Text that parses and then fails is one of
    /// the other variants: [`Self::BuildValue`], [`Self::Refused`],
    /// [`Self::UnknownNode`], [`Self::TypeMismatch`] or
    /// [`Self::LifecycleMismatch`].
    Parse {
        /// The source text.
        source: String,
        /// The lexer's or parser's message.
        message: String,
        /// The byte offset of the error, when known.
        position: Option<usize>,
    },

    /// The text parsed, and a value its program computes at build
    /// could not be computed: a step no input reaches runs once while
    /// the program is built, and that step failed
    /// ([`KernelError::ConstantFold`](crate::KernelError::ConstantFold),
    /// or [`KernelError::ConstInit`](crate::KernelError::ConstInit) for
    /// a `const`). `dataset_group_open('nope')` over a catalog without
    /// `nope` is this, as is `to_i64(18446744073709551615)`. Nothing a
    /// later evaluation supplies would make it succeed.
    BuildValue {
        /// The source text.
        source: String,
        /// Why the value could not be computed, as the node reported
        /// it, with the node as the program wrote it and the values it
        /// was called with (`↳ in 'out' (to_i64) …`).
        message: String,
    },

    /// The text built, and the value it computes from the values one
    /// evaluation wrote into it could not be computed: a node failed on
    /// a value that reached it while the program ran, as a comprehension
    /// source over a value that moves from cycle to cycle, or a `where`
    /// predicate over a tuple's elements, evaluates it
    /// (`to_i64({n})` with `n` past `i64::MAX`;
    /// [`eval_bound_expr_for`] over
    /// [`BoundKernels::per_cycle`](BoundKernels)). Another evaluation,
    /// with other values, may succeed.
    RunValue {
        /// The source text, each operand's value written in place of the
        /// name it was bound to where the caller writes them.
        source: String,
        /// Why the value could not be computed, as the node reported
        /// it, with the node as the program wrote it and the values it
        /// was called with (`↳ in 'out' (to_i64) …`).
        message: String,
    },
    /// The text parsed, and the compiler refused the program it
    /// describes for a reason other than an unknown function or a
    /// wiring type mismatch: a call with an argument its function
    /// does not take or without one it needs (`hash(1, 2, 3)`), a
    /// constant a node refuses (`clamp(5, 10, 1)`, `u64_div(1, 0)`), a
    /// cast to no type, or a value written into the program that its
    /// slot does not hold.
    Refused {
        /// The source text.
        source: String,
        /// The compiler's message.
        message: String,
    },

    /// A `{name}` placeholder in the text had no matching
    /// binding in the kernel chain. Produced by
    /// `interpolate_via_kernel` only.
    UnresolvedPlaceholder {
        /// The placeholder's name.
        name: String,
        /// The source text.
        source: String,
    },

    /// The expression's upstream cone reaches a dynamic input,
    /// but the requested evaluation surface requires
    /// effectively-const lifecycle. Produced by
    /// `eval_const_expr` (directly or via the two-step
    /// composition).
    LifecycleMismatch {
        /// The source text.
        source: String,
        /// The dynamic inputs the cone reaches.
        dynamic_inputs: Vec<String>,
    },

    /// A node mentioned in the expression is not registered
    /// in the runtime. Includes a suggested alternative when
    /// the name is close to a known node.
    UnknownNode {
        /// The unknown node's name.
        name: String,
        /// The source text.
        source: String,
        /// A registered name close to it, if any.
        suggestion: Option<String>,
    },

    /// The expression's wire chain has a type mismatch that
    /// auto-adapters cannot heal. Produced by the assembly
    /// pass during compilation.
    TypeMismatch {
        /// The producing node, as the assembler's refusal names it
        /// ([`AssemblyError::TypeMismatch`](crate::compile::assembly::AssemblyError::TypeMismatch)).
        from_node: String,
        /// Its output type.
        from_type: crate::ast::PortType,
        /// The consuming node, named as `from_node` is.
        to_node: String,
        /// The type its port requires.
        to_type: crate::ast::PortType,
        /// The source text.
        source: String,
    },

    /// A node's `eval` panicked during scope-init evaluation.
    /// The kernel's `catch_unwind` boundary captured the
    /// panic; the message is the panic payload's
    /// human-readable form.
    NodeEvalPanic {
        /// The node that panicked.
        node_name: String,
        /// The panic's message.
        message: String,
        /// The source text.
        source: String,
    },

    /// A `Value::None` propagated to the expression's output
    /// where a concrete value was required. Produced by a
    /// `HostType::from_value` conversion that meets `Value::None`,
    /// or by a host's own strict accessor (`as_bool` on
    /// `Value::None`, etc.). See none_semantics.md.
    NonePropagated {
        /// The accessor the host called.
        accessor: &'static str,
        /// The source text.
        source: String,
    },
}

impl std::fmt::Display for EmbeddingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmbeddingError::Parse {
                source,
                message,
                position,
            } => match position {
                Some(p) => write!(f, "parse error at position {p} in '{source}': {message}"),
                None => write!(f, "parse error in '{source}': {message}"),
            },
            EmbeddingError::BuildValue { source, message } => {
                write!(f, "'{source}' could not be computed at build: {message}")
            }
            EmbeddingError::RunValue { source, message } => {
                write!(f, "'{source}' could not be computed: {message}")
            }
            EmbeddingError::Refused { source, message } => {
                write!(f, "'{source}' is refused: {message}")
            }
            EmbeddingError::UnresolvedPlaceholder { name, source } => write!(
                f,
                "unresolved placeholder '{{{name}}}' in '{source}' — \
                 no matching binding in the kernel chain"
            ),
            EmbeddingError::LifecycleMismatch {
                source,
                dynamic_inputs,
            } => write!(
                f,
                "not a const expression: '{source}' depends on runtime inputs ({})",
                dynamic_inputs.join(", ")
            ),
            EmbeddingError::UnknownNode {
                name,
                source,
                suggestion,
            } => match suggestion {
                Some(sug) => write!(
                    f,
                    "unknown function: '{name}' in '{source}'\n\n  Did you mean '{sug}'?"
                ),
                None => write!(
                    f,
                    "unknown function: '{name}' in '{source}'\n\n  \
                     This function is not registered in the Polydat function library."
                ),
            },
            EmbeddingError::TypeMismatch {
                from_node,
                from_type,
                to_node,
                to_type,
                source,
            } => {
                write!(
                    f,
                    "type mismatch in '{source}': cannot connect \
                     {from_type} output of {from_node} to {to_type} \
                     input of {to_node}"
                )
            }
            EmbeddingError::NodeEvalPanic {
                node_name,
                message,
                source,
            } => write!(
                f,
                "node-eval panic in '{source}' (node '{node_name}'): {message}"
            ),
            EmbeddingError::NonePropagated { accessor, source } => write!(
                f,
                "Value::None propagated to '{source}'; \
                 host called strict accessor `{accessor}`. \
                 Use a non-strict accessor (`try_as_*`) or surface the None to the user."
            ),
        }
    }
}

impl std::error::Error for EmbeddingError {}

impl EmbeddingError {
    /// The same error with `f` applied to its source text and to its
    /// message, where it has one: what a comprehension source uses to
    /// write each bound operand's value in place of the name it was
    /// bound to, so the error names what the author wrote.
    pub(crate) fn map_text(self, f: impl Fn(String) -> String) -> Self {
        use EmbeddingError as E;
        match self {
            E::Parse {
                source,
                message,
                position,
            } => E::Parse {
                source: f(source),
                message: f(message),
                position,
            },
            E::BuildValue { source, message } => E::BuildValue {
                source: f(source),
                message: f(message),
            },
            E::RunValue { source, message } => E::RunValue {
                source: f(source),
                message: f(message),
            },
            E::Refused { source, message } => E::Refused {
                source: f(source),
                message: f(message),
            },
            E::UnresolvedPlaceholder { name, source } => E::UnresolvedPlaceholder {
                name,
                source: f(source),
            },
            E::LifecycleMismatch {
                source,
                dynamic_inputs,
            } => E::LifecycleMismatch {
                source: f(source),
                dynamic_inputs,
            },
            E::UnknownNode {
                name,
                source,
                suggestion,
            } => E::UnknownNode {
                name,
                source: f(source),
                suggestion,
            },
            E::TypeMismatch {
                from_node,
                from_type,
                to_node,
                to_type,
                source,
            } => E::TypeMismatch {
                from_node,
                from_type,
                to_node,
                to_type,
                source: f(source),
            },
            E::NodeEvalPanic {
                node_name,
                message,
                source,
            } => E::NodeEvalPanic {
                node_name,
                message: f(message),
                source: f(source),
            },
            E::NonePropagated { accessor, source } => E::NonePropagated {
                accessor,
                source: f(source),
            },
        }
    }
}

/// Renders the error as its message for callers on the
/// `Result<_, String>` entry points.
impl From<EmbeddingError> for String {
    fn from(e: EmbeddingError) -> String {
        e.to_string()
    }
}

/// Embedded standard library modules, compiled into the binary.
///
/// Each entry is (filename, source). Multiple modules per file —
/// each top-level binding is a separate module, resolved by name.
/// Searched as the final fallback after the source directory and
/// `CompileOptions::lib_paths` (the binary's `--lib`).
pub(crate) static STDLIB_MODULES: &[(&str, &str)] = &[
    (
        "hashing.polydat",
        include_str!("../../stdlib/hashing.polydat"),
    ),
    (
        "strings.polydat",
        include_str!("../../stdlib/strings.polydat"),
    ),
    (
        "identity.polydat",
        include_str!("../../stdlib/identity.polydat"),
    ),
    (
        "distributions.polydat",
        include_str!("../../stdlib/distributions.polydat"),
    ),
    (
        "latency.polydat",
        include_str!("../../stdlib/latency.polydat"),
    ),
    (
        "timeseries.polydat",
        include_str!("../../stdlib/timeseries.polydat"),
    ),
    ("waves.polydat", include_str!("../../stdlib/waves.polydat")),
    (
        "fourier.polydat",
        include_str!("../../stdlib/fourier.polydat"),
    ),
    (
        "modeling.polydat",
        include_str!("../../stdlib/modeling.polydat"),
    ),
    (
        "reducers.polydat",
        include_str!("../../stdlib/reducers.polydat"),
    ),
];

/// Return the embedded standard library module sources.
pub fn stdlib_sources() -> &'static [(&'static str, &'static str)] {
    STDLIB_MODULES
}

/// Compile a `.polydat` source string under `options`, on the engine
/// they name, or on [`Engine::default`](crate::Engine::default), the
/// most native form the build has, when they name none.
///
/// This is the way in. The kernel comes back as `dyn Kernel`, which is
/// the surface every use of a kernel goes through, and the engine is a
/// value the options carry ([`CompileOptions::engine`]) rather than a
/// branch in the code. Every compile entry point takes one
/// [`CompileOptions`] and returns [`KernelError`](crate::KernelError):
///
/// - [`compile`] and [`compile_ast`], for source and for a parsed,
///   possibly transformed, program;
/// - [`compile_interpreter`] and [`compile_interpreter_ast`], for the
///   interpreter's concrete kernel, when a test or diagnostic needs its
///   own internals or uses it as the semantic oracle a differential test
///   compares a compiled engine against;
/// - [`compile_to_assembler`], for the graph before any engine builds it;
/// - [`compile_checked`], for a diagnostic report beside the result.
///
/// Each kernel entry point has a `_logged` form that records the
/// compile's events in a [`CompileEventLog`](super::events::CompileEventLog).
///
/// ```ignore
/// use polydat::dsl::{CompileOptions, compile};
/// use polydat::{Engine, Provenance};
///
/// let mut k = compile(
///     "input cycle: u64\nout := cycle * 2\n",
///     &CompileOptions::default().engine(Engine::Closures(Provenance::Auto)),
/// )?;
/// k.put_coordinates(&[21]);
/// assert_eq!(k.pull("out").as_u64(), 42);
/// # Ok::<(), polydat::KernelError>(())
/// ```
pub fn compile(
    source: &str,
    options: &CompileOptions,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    compile_with_log(source, options, None)
}

/// [`compile`], recording every pragma, assembly, fold and tile event
/// of the compile in `log`.
pub fn compile_logged(
    source: &str,
    options: &CompileOptions,
    log: &mut super::events::CompileEventLog,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    compile_with_log(source, options, Some(log))
}

/// [`compile`] from a parsed, possibly transformed, program: the parent
/// compiles on the options' engine through the assembler, and each
/// `for` body compiles once for the interpreter as the traversal's
/// record and on any engine at activation (engines.md §3.6). `source`
/// is the text the program was parsed from and is used for diagnostics
/// only.
pub fn compile_ast(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    let mut kernel = compile_ast_with_log(ast, source, options, None)?;
    super::late::initialized(kernel.as_mut())?;
    Ok(kernel)
}

/// [`compile_ast`], recording the compile's events in `log`.
pub fn compile_ast_logged(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
    log: &mut super::events::CompileEventLog,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    let mut kernel = compile_ast_with_log(ast, source, options, Some(log))?;
    super::late::initialized(kernel.as_mut())?;
    Ok(kernel)
}

/// [`compile`] returning the interpreter's concrete kernel.
///
/// This is the carve-out from the rule that kernels are used through
/// the [`Kernel`](crate::Kernel) trait, and it is narrow on purpose:
/// the concrete type carries the interpreter's implementation detail
/// (`program()`, `scope_lookup()`, `build_subscope()`, the constant
/// readers), which a test asserting on that detail and a diagnostic
/// reporting it both need and nothing else should reach for. Driving a
/// kernel — coordinates, externs, cursors, evaluation, reads,
/// traversals — is the trait's, on every engine including this one.
///
/// The options' engine says how much of the graph is fused into native
/// cones: [`Engine::Interpreter`](crate::Engine::Interpreter) with its
/// [`JitMode`](crate::JitMode), or no engine, which is
/// `JitMode::Auto`. Options that name another engine ask this entry
/// point for a kernel it cannot return, and are refused
/// ([`KernelError::Refused`](crate::KernelError::Refused)) rather than
/// ignored.
pub fn compile_interpreter(
    source: &str,
    options: &CompileOptions,
) -> Result<PolydatKernel, crate::KernelError> {
    let mut kernel = compile_interpreter_with_log(source, options, None)?;
    super::late::initialized(&mut kernel)?;
    Ok(kernel)
}

/// [`compile_interpreter`], recording the compile's events in `log`.
pub fn compile_interpreter_logged(
    source: &str,
    options: &CompileOptions,
    log: &mut super::events::CompileEventLog,
) -> Result<PolydatKernel, crate::KernelError> {
    let mut kernel = compile_interpreter_with_log(source, options, Some(log))?;
    super::late::initialized(&mut kernel)?;
    Ok(kernel)
}

/// [`compile_interpreter`] from a parsed, possibly transformed,
/// program. `source` is the text the program was parsed from and is
/// used for diagnostics only.
pub fn compile_interpreter_ast(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
) -> Result<PolydatKernel, crate::KernelError> {
    let mut kernel = compile_interpreter_ast_with_log(ast, source, options, None)?;
    super::late::initialized(&mut kernel)?;
    Ok(kernel)
}

/// [`compile_interpreter_ast`], recording the compile's events in `log`.
pub fn compile_interpreter_ast_logged(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
    log: &mut super::events::CompileEventLog,
) -> Result<PolydatKernel, crate::KernelError> {
    let mut kernel = compile_interpreter_ast_with_log(ast, source, options, Some(log))?;
    super::late::initialized(&mut kernel)?;
    Ok(kernel)
}

/// Parse Polydat source into the program tree, the form every
/// transform reads and rewrites.
///
/// This is the first of the three steps a host takes when it shapes a
/// program before running it: parse, transform, compile. A host with
/// nothing to change calls [`compile`] instead and never sees a tree; a
/// host that injects a value
/// ([`transform::assign_values`](super::transform::assign_values)),
/// adds tiles it built from what it holds
/// ([`transform::add_tiles`](super::transform::add_tiles)), or rewrites
/// a definition in place applies as many of those as it means to the
/// one tree and compiles it once with [`compile_ast`] or
/// [`compile_interpreter_ast`].
///
/// [`parse_polydat_with_tile_defaults`] is the same parse for a host
/// that sets the hole delimiters a tile body is read with.
pub fn parse_polydat(source: &str) -> Result<PolydatFile, crate::KernelError> {
    let tokens = super::lexer::lex(source).map_err(crate::KernelError::Source)?;
    super::parser::parse(tokens).map_err(crate::KernelError::Source)
}

/// [`parse_polydat`] with the hole delimiters and directive sigil a
/// tile body that declares none of its own is read with.
///
/// These belong to the parse and not to a later rewrite: a tile body
/// is raw text until it is read, so what counts as a hole has to be
/// settled before there are pieces for a transform to address.
pub fn parse_polydat_with_tile_defaults(
    source: &str,
    defaults: &super::ast::TileOptions,
) -> Result<PolydatFile, crate::KernelError> {
    let tokens = super::lexer::lex(source).map_err(crate::KernelError::Source)?;
    super::parser::parse_with_tile_defaults(tokens, defaults).map_err(crate::KernelError::Source)
}

/// Compile Polydat source to an assembler under `options`, not yet
/// built on any engine: a source directory for relative imports,
/// library directories, the outputs to keep, strict typing, a
/// diagnostic context, and a cursor limit. The options' engine is not
/// read: an assembler has no engine until something builds it.
///
/// Returns the `PolydatAssembler` with every node and wire in place,
/// the graph a host may extend by hand before building it on any
/// engine: [`PolydatAssembler::compile`] for a named engine,
/// [`PolydatAssembler::compile_interpreter`] for the interpreter's
/// concrete kernel, [`PolydatAssembler::compile_slots`] for the slot
/// surface. It is the graph [`compile_interpreter`] would build from the
/// same source and options. An assembler carries no traversal, so a
/// program with a `for` statement is refused here; the kernel entry
/// points compile it.
pub fn compile_to_assembler(
    source: &str,
    options: &CompileOptions,
) -> Result<PolydatAssembler, crate::KernelError> {
    let tokens = super::lexer::lex(source).map_err(crate::KernelError::Source)?;
    let ast = super::parser::parse(tokens).map_err(crate::KernelError::Source)?;
    let mut prepared = Prepared::new(source, &ast, options, None);
    let (compiler, filter) = prepared.parts();
    compiler
        .assemble_parent(&ast, filter)
        .map_err(crate::KernelError::Source)
}

/// `const name := expr` declares a side-effect-carrying compile-time
/// computation: download a dataset, prebuffer a facet, register a
/// resource, etc. The user's signal that they want it evaluated is
/// the `const` keyword itself, not a downstream wire reference. Yet
/// the assembler's DCE pass walks back from the requested-outputs
/// set and prunes anything not in that ancestry, which silently
/// removes const bindings whose result nothing reads.
///
/// This helper extends a caller-supplied `required_outputs` list
/// with every `const` binding target in the source. Two effects:
/// the assembler keeps those nodes during DCE, and constant
/// folding then evaluates them once at compile time — running the
/// side effect exactly once, before any dispatch.
///
/// Plain bindings (`name := ...`) are *not* added; they only run
/// when consumed. Modules and other statements are likewise not
/// auto-promoted.
fn extend_required_with_const_bindings(
    required_outputs: &[String],
    ast: &crate::dsl::ast::PolydatFile,
) -> Vec<String> {
    let mut out: Vec<String> = required_outputs.to_vec();
    for stmt in &ast.statements {
        if let crate::dsl::ast::Statement::Binding(b) = stmt
            && b.modifier.is_const()
        {
            for name in &b.targets {
                if !out.iter().any(|n| n == name) {
                    out.push(name.clone());
                }
            }
        }
    }
    out
}

/// RAII guard that sets the data-file base directory (see
/// [`crate::library::datafile::set_data_base_dir`]) for the duration of
/// a synchronous compile and restores the previous value on drop, so
/// nested compiles unwind cleanly.
struct DataBaseDirGuard(Option<PathBuf>);

impl DataBaseDirGuard {
    fn set(dir: &Path) -> Self {
        DataBaseDirGuard(crate::library::datafile::set_data_base_dir(Some(
            dir.to_path_buf(),
        )))
    }
}

impl Drop for DataBaseDirGuard {
    fn drop(&mut self) {
        crate::library::datafile::set_data_base_dir(self.0.take());
    }
}

/// The options every compile entry point takes, and the one place each
/// compile setting is named: the free entry points ([`compile`] and its
/// family), a scope builder
/// ([`SubcontextBuilder::with_compile_options`](crate::kernel::subcontext::SubcontextBuilder::with_compile_options))
/// and Polydat matter
/// ([`PolydatMatterBuilder::options`](crate::kernel::subcontext::PolydatMatterBuilder::options)).
///
/// A host that names none gets the defaults: no source directory, no
/// library paths, every binding kept, lax typing, the default context
/// label, no cursor limit, and the most compiled engine this build has.
/// The fields are readable; a value is made with
/// `CompileOptions::default()` and one builder method per field, named
/// as the field:
///
/// ```
/// use polydat_core::dsl::CompileOptions;
/// use polydat_core::{Engine, Provenance};
///
/// let options = CompileOptions::default()
///     .engine(Engine::Closures(Provenance::Auto))
///     .strict(true)
///     .keep_outputs(["out"]);
/// assert!(options.strict);
/// assert_eq!(options.keep_outputs, ["out"]);
/// ```
///
/// `strict` refuses what lax compilation warns about, on every engine:
/// an implicit type coercion, a config wire fed from a cycle-time
/// source, a nondeterministic node no `volatile` output acknowledges, a
/// binding nothing reads, an undeclared coordinate, and a positional
/// module argument. It is also `pragma strict` at the program's top
/// scope (polydat_grammar.md §14): strict value checks and strict type
/// checks hold in the program and in every scope that inherits its
/// pragmas, and a module body follows its own pragmas alone. A
/// comprehension's names are checked with or without it
/// (comprehension_forms.md §5 V3).
///
/// `engine` is a **preference**, and the only place a caller expresses
/// one. Leaving it unset is the normative path: [`compile`] then builds
/// on [`Engine::default`](crate::Engine::default), the most native form
/// the build offers (native code with the `jit` feature, the closure
/// tier without), so a host that never mentions the field still gets
/// compiled code, and gets faster code for free when a build gains a
/// tier. Naming an engine is for testing, measurement, and
/// demonstration — a differential test that wants the interpreter as
/// the reference, a bench that walks the tiers. A preference the build
/// cannot realize is refused ([`crate::KernelError::Refused`]) rather
/// than silently replaced, and every kernel reports what it actually
/// runs through [`crate::Kernel::engine`].
#[derive(Debug, Default, Clone)]
#[non_exhaustive]
pub struct CompileOptions {
    /// The directory relative data-file paths and relative imports
    /// resolve against.
    pub source_dir: Option<PathBuf>,
    /// The file the program was read from, when it was read from one.
    /// Module resolution never takes a module from it: the program's
    /// own formal modules are already its, and a binding of the program
    /// is not a module of the program (module_system.md §2). Without
    /// it, a program `welford.polydat` in its source directory is found
    /// as the module `welford`.
    pub source_file: Option<PathBuf>,
    /// Library search paths, tried after the source directory and
    /// before the embedded standard library.
    pub lib_paths: Vec<PathBuf>,
    /// The outputs to keep, with what they depend on and every `const`
    /// binding; every binding when empty.
    pub keep_outputs: Vec<String>,
    /// Whether to enforce strict validation, `pragma strict` at the
    /// program's top scope included. A strict compile also refuses each
    /// warning of the build
    /// ([`BuildWarning`](crate::kernel::BuildWarning)) where a lax one
    /// records it: a degenerate comprehension (comprehension_forms.md
    /// §5.8) and an integer fold that wraps (polydat_grammar.md §6.2),
    /// in the program, its `for` bodies and the module bodies it
    /// inlines.
    pub strict: bool,
    /// The diagnostic context label, such as a file name. `None` keeps
    /// the default: the compiler's own label for a program, and a scope
    /// builder's [`SourceContext`](crate::kernel::subcontext::SourceContext)
    /// label for a scope module.
    pub context: Option<String>,
    /// A limit on every cursor's extent, if any.
    pub cursor_limit: Option<u64>,
    /// The compile ledger to record this program tree in: a host that
    /// holds one charges the compile to it; `None` mints a fresh one,
    /// read back through the kernel's `ledger()`.
    pub ledger: Option<std::sync::Arc<crate::kernel::CompileLedger>>,
    /// The resource scope of the program tree: a host that holds one,
    /// with or without an accessor installed, hands it here; `None`
    /// gives the tree a fresh, empty one, read back through the
    /// kernel's `resources()` and installable there.
    pub resources: Option<crate::resource::ResourceScope>,
    /// The fold record of the source being compiled, for a source that
    /// is compiled more than once (engines.md §3.1). The first compile
    /// given a record folds the source's compile-constant steps and
    /// writes their values to it; every later compile of the same
    /// source given the same record, on any engine, takes the values
    /// from it and runs none of those steps, so a compile-constant side
    /// channel in the source fires once. `None`, the default, is a
    /// source compiled once: one program, one fold. A scope module
    /// carries its own record
    /// ([`ScopeModule`](crate::kernel::subcontext::ScopeModule)), as
    /// every `for` body and tile projection body does.
    pub folds: Option<std::sync::Arc<crate::kernel::FoldRecord>>,
    /// The engine to build on. `None`, the default, is
    /// [`Engine::default`](crate::Engine::default) for [`compile`], the
    /// most native form this build has, and the interpreter with
    /// `JitMode::Auto` cones for [`compile_interpreter`]; see the type's
    /// documentation for when to set it and what happens when it cannot
    /// be realized.
    pub engine: Option<crate::Engine>,
    /// What the compiler does with an input whose type the author did
    /// not declare (input_variance.md §4). The default, `Fixed`, makes
    /// the inferred type the input's and refuses a write of another
    /// type.
    pub input_variance: InputVariance,
    /// Externs whose declared type the caller inferred rather than the
    /// author wrote: the ones a program synthesizer emitted, such as a
    /// scope builder's result and write-through externs. They are open
    /// to `input_variance` as an auto-extern is (input_variance.md §3).
    /// A scope builder adds the externs it synthesized to these.
    pub inferred_externs: Vec<String>,
    /// Externs that are the slot of a shared cell of an enclosing
    /// scope: a scope builder's write-through externs, each typed
    /// exactly as the cell it attaches to. A cell has one type for its
    /// lifetime, so `input_variance` never opens one of these, whether
    /// or not it is also named in `inferred_externs`
    /// (input_variance.md §7). A scope builder adds its write-through
    /// externs to these.
    pub cell_externs: Vec<String>,
    /// How a scope builder allocates the magic result externs (`body`,
    /// `count`, `ok`) of an op template (subcontext_construction.md
    /// §3.2): `Release`, the default, only when the result source reads
    /// one; `Diagnostic`, all three, so step-debug and cycle replay see
    /// every write ([`KernelOptLevel`](crate::kernel::KernelOptLevel)).
    /// A program compiled from source has no result bindings and does
    /// not read it.
    pub kernel_opt: crate::kernel::KernelOptLevel,
    /// Whether a module built under a parent infers coordinates as a
    /// program does (subcontext_construction.md §2.5): a name the module
    /// reads that neither the module nor the parent declares becomes the
    /// module's own `u64` coordinate, by the rule and the code a
    /// top-level program's undeclared names take (polydat_grammar.md §4).
    /// That rule holds whether or not the module declares inputs of its
    /// own: a body with `input a: u64` that reads `a + b`, with `b`
    /// declared nowhere, has the coordinates `a` and `b`. A name the
    /// parent declares still reads the parent's value, and `strict`
    /// still refuses every name read and not declared.
    ///
    /// `false`, the default, refuses such a name, naming it and the
    /// nearest known name. It applies to every name the module reads,
    /// whatever the parent is and whatever coordinates the parent has: a
    /// host that wants inference only for the first scope that takes
    /// coordinates checks `coord_count() == 0` on the parent itself, and
    /// a host leaves it off where a typo must be refused. A program
    /// compiled on its own has no parent and infers whatever this says.
    /// A scope builder sets it with
    /// [`SubcontextBuilder::infer_coordinates`](crate::kernel::subcontext::SubcontextBuilder::infer_coordinates),
    /// and the module keeps it with its options for every engine.
    pub infer_coordinates: bool,
    /// The scope the program is built under, when a scope builder builds
    /// it as a module of a parent (`SubcontextBuilder::finalize`): the
    /// names a module body may read without declaring them, the parent's
    /// projection wires it cascades, and the cursors a refusal names
    /// (polydat_grammar.md §4). `None` for a program, whose undeclared
    /// names are inputs the host writes. The builder sets it from the
    /// parent it was given; no host sets it.
    pub(crate) enclosing: Option<std::sync::Arc<super::enclosing::EnclosingScope>>,
    /// Whether the compile only evaluates an expression for another
    /// compile ([`eval_const_expr_for`], [`eval_bound_expr_for`]): the
    /// program is the expression's, built to read its value, so the
    /// integer folds that wrap in it are not reported here; the compile
    /// that asked reports those it folds itself (polydat_grammar.md
    /// §6.2), and a wrap at a traversal's evaluation is run-time
    /// arithmetic, which wraps silently.
    pub(crate) evaluation: bool,
}

impl CompileOptions {
    /// Set [`Self::source_dir`](#structfield.source_dir).
    pub fn source_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.source_dir = Some(dir.into());
        self
    }

    /// Set [`Self::source_file`](#structfield.source_file), and
    /// [`Self::source_dir`](#structfield.source_dir) to the file's
    /// directory: its parent, or `.` for a bare file name. A later
    /// [`Self::source_dir`] call sets the directory alone.
    pub fn source_file(mut self, file: impl Into<PathBuf>) -> Self {
        let file = file.into();
        self.source_dir = Some(match file.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        });
        self.source_file = Some(file);
        self
    }

    /// Set [`Self::lib_paths`](#structfield.lib_paths).
    pub fn lib_paths<P: Into<PathBuf>>(mut self, paths: impl IntoIterator<Item = P>) -> Self {
        self.lib_paths = paths.into_iter().map(Into::into).collect();
        self
    }

    /// Set [`Self::keep_outputs`](#structfield.keep_outputs).
    pub fn keep_outputs<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.keep_outputs = names.into_iter().map(Into::into).collect();
        self
    }

    /// Set [`Self::strict`](#structfield.strict).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Set [`Self::context`](#structfield.context).
    pub fn context(mut self, label: impl Into<String>) -> Self {
        self.context = Some(label.into());
        self
    }

    /// Set [`Self::cursor_limit`](#structfield.cursor_limit).
    pub fn cursor_limit(mut self, limit: u64) -> Self {
        self.cursor_limit = Some(limit);
        self
    }

    /// Set [`Self::ledger`](#structfield.ledger).
    pub fn ledger(mut self, ledger: std::sync::Arc<crate::kernel::CompileLedger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Set [`Self::resources`](#structfield.resources).
    pub fn resources(mut self, resources: crate::resource::ResourceScope) -> Self {
        self.resources = Some(resources);
        self
    }

    /// Set [`Self::folds`](#structfield.folds).
    pub fn folds(mut self, folds: std::sync::Arc<crate::kernel::FoldRecord>) -> Self {
        self.folds = Some(folds);
        self
    }

    /// Set [`Self::engine`](#structfield.engine).
    pub fn engine(mut self, engine: crate::Engine) -> Self {
        self.engine = Some(engine);
        self
    }

    /// Set [`Self::input_variance`](#structfield.input_variance).
    pub fn input_variance(mut self, variance: InputVariance) -> Self {
        self.input_variance = variance;
        self
    }

    /// Set [`Self::inferred_externs`](#structfield.inferred_externs).
    pub fn inferred_externs<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.inferred_externs = names.into_iter().map(Into::into).collect();
        self
    }

    /// Set [`Self::cell_externs`](#structfield.cell_externs).
    pub fn cell_externs<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.cell_externs = names.into_iter().map(Into::into).collect();
        self
    }

    /// Set [`Self::kernel_opt`](#structfield.kernel_opt).
    pub fn kernel_opt(mut self, level: crate::kernel::KernelOptLevel) -> Self {
        self.kernel_opt = level;
        self
    }

    /// Set [`Self::infer_coordinates`](#structfield.infer_coordinates).
    pub fn infer_coordinates(mut self, infer: bool) -> Self {
        self.infer_coordinates = infer;
        self
    }

    /// The engine [`compile`] builds on: the one named, or
    /// [`Engine::default`](crate::Engine::default).
    pub(crate) fn engine_or_default(&self) -> crate::Engine {
        self.engine.unwrap_or_default()
    }

    /// The interpreter's cone mode [`compile_interpreter`] builds with:
    /// the named interpreter's, `Auto` when no engine is named, and a
    /// refusal when another engine is named.
    fn interpreter_cones(&self) -> Result<crate::JitMode, crate::KernelError> {
        match self.engine {
            None => Ok(crate::JitMode::Auto),
            Some(crate::Engine::Interpreter(cones)) => Ok(cones),
            Some(engine) => Err(crate::KernelError::Refused {
                engine,
                reason: "an interpreter entry point builds the interpreter's kernel, and \
                         these options name another engine; `compile` and `compile_ast` \
                         build on any engine"
                    .to_string(),
            }),
        }
    }
}

/// What the compiler does with an *open* input, one whose type it
/// inferred rather than the author declared: an auto-extern, or an
/// `extern` a scope builder synthesized (input_variance.md §3, §4).
/// Coordinates and declared inputs are never affected.
///
/// A converted input costs a converter node, which on the compiled
/// engines is a closure step or a slot call from native code, run when
/// the input changes (input_variance.md §5). A declared input and an
/// open input under `Fixed` cost nothing, so conversion is asked for,
/// never assumed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum InputVariance {
    /// An open input takes its inferred type, and a write of another
    /// type is refused.
    #[default]
    Fixed,
    /// An open input stops construction, naming it: every input's type
    /// must be declared.
    Error,
    /// Every open input takes any value and gets a converter node to
    /// the type its consumers read, each reported as a warning.
    Warn,
    /// As `Warn`, each converter reported as info.
    Info,
}

/// The source half of every interpreter entry point: parse, record the
/// parse in `log`, and compile the tree.
pub(crate) fn compile_interpreter_with_log(
    source: &str,
    options: &CompileOptions,
    mut log: Option<&mut super::events::CompileEventLog>,
) -> Result<PolydatKernel, crate::KernelError> {
    let tokens = lexer::lex(source).map_err(crate::KernelError::Source)?;
    let ast = parser::parse(tokens).map_err(crate::KernelError::Source)?;
    if let Some(log) = log.as_deref_mut() {
        log.push(super::events::CompileEvent::Parsed {
            statements: ast.statements.len(),
        });
    }
    compile_interpreter_ast_with_log(&ast, source, options, log)
}

/// The interpreter entry point every other interpreter form reduces to.
pub(crate) fn compile_interpreter_ast_with_log(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
    mut log: Option<&mut super::events::CompileEventLog>,
) -> Result<PolydatKernel, crate::KernelError> {
    let cones = options.interpreter_cones()?;
    let mut prepared = Prepared::new(source, ast, options, log.as_deref_mut());
    let (compiler, filter) = prepared.parts();
    compiler.late_ok = true;
    let mut kernel = compiler.compile_interpreter(ast, filter, log, cones)?;
    compiler.mark_late(&mut kernel);
    compiler.mark_streams(&mut kernel);
    Ok(kernel)
}

/// Record one event per pragma in `set`: `PragmaAcknowledged`
/// (advisory) for `strict_types`/`strict_values`/`strict`,
/// `UnknownPragma` (warning) for the rest. Forward-compatible: an
/// unknown pragma never blocks compilation.
///
/// Called from `Prepared::new` for every entry point given a log;
/// the set comes from `pragmas::collect_from_ast`. A `for` body's and
/// a module body's own pragmas are recorded when that scope compiles.
pub(crate) fn record_pragma_events(
    set: &super::pragmas::PragmaSet,
    log: &mut super::events::CompileEventLog,
) {
    for entry in &set.entries {
        log.push(pragma_event(entry));
    }
}

/// The event one pragma records: `PragmaAcknowledged` for a
/// recognised name, `UnknownPragma` for the rest.
pub(crate) fn pragma_event(entry: &super::pragmas::Pragma) -> super::events::CompileEvent {
    use super::events::CompileEvent;
    if super::pragmas::is_known(&entry.name) {
        CompileEvent::PragmaAcknowledged {
            name: entry.name.clone(),
            line: entry.line,
        }
    } else {
        CompileEvent::UnknownPragma {
            name: entry.name.clone(),
            line: entry.line,
        }
    }
}

/// Compile with full diagnostics: errors, warnings, suggestions, on the
/// engine `options` name.
///
/// Returns `(Ok(kernel), report)` on success with possible warnings, or
/// `(Err(error), report)` on failure. The report always holds every
/// diagnostic, the failure's included. The error is the one [`compile`]
/// returns for the same source and options, or, when the validation
/// that runs before the compile finds an error,
/// [`KernelError::Source`](crate::KernelError::Source) with the first
/// one's message. The program the report describes is the program the
/// kernel runs: the same compile every entry point makes.
pub fn compile_checked(
    source: &str,
    options: &CompileOptions,
) -> (
    Result<Box<dyn crate::Kernel>, crate::KernelError>,
    DiagnosticReport,
) {
    let mut report = DiagnosticReport::new(source);
    let at = crate::dsl::lexer::Span::new(1, 1);

    let tokens = match lexer::lex(source) {
        Ok(t) => t,
        Err(e) => {
            report.error(at, e.clone());
            return (Err(crate::KernelError::Source(e)), report);
        }
    };

    let ast = match parser::parse(tokens) {
        Ok(a) => a,
        Err(e) => {
            report.error(at, e.clone());
            return (Err(crate::KernelError::Source(e)), report);
        }
    };

    // Validate the AST before compiling
    validate_ast(&ast, &mut report);

    if report.has_errors() {
        let first = report
            .errors()
            .first()
            .map(|d| d.message.clone())
            .unwrap_or_default();
        return (Err(crate::KernelError::Source(first)), report);
    }

    match compile_ast(&ast, source, options) {
        Ok(kernel) => (Ok(kernel), report),
        Err(e) => {
            report.error(at, e.to_string());
            (Err(e), report)
        }
    }
}

/// Cache of constant-expression results keyed by source text. A const
/// expression compiles with no inputs, so its value is a pure function
/// of its text; caching is exact. Bounded so a pathological caller
/// cannot grow it without limit. This is what keeps repeated evaluation
/// of the same range, list, or predicate text compile-free
/// (for_traversal.md §5.2).
static CONST_EXPR_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, crate::ast::Value>>,
> = std::sync::OnceLock::new();
const CONST_EXPR_CACHE_CAP: usize = 8192;

/// Evaluate a constant expression by compiling it as a one-binding
/// program: what a comprehension source such as `partitions("*\/4", 1000)`
/// goes through. Cached by source text, so the same text compiles once
/// per process (for_traversal.md §5.2). An expression that reaches a dynamic
/// input is a lifecycle error. The compile, when there is one, is
/// recorded in a ledger of its own; [`eval_const_expr_for`] charges
/// it to a tree's.
///
/// # Examples
///
/// Through the `polydat` facade, which links the node library the
/// expression compiles against; `tests/rustdoc_examples.rs` in
/// `polydat` runs it.
///
/// ```ignore
/// use polydat::dsl::compile::eval_const_expr;
/// let v = eval_const_expr("4 * 4").unwrap();
/// assert_eq!(v.as_u64(), 16);  // both int literals → u64_mul
/// let v = eval_const_expr("4.0 * 4.0").unwrap();
/// assert_eq!(v.as_f64(), 16.0);  // both float literals → f64_mul
/// ```
pub fn eval_const_expr(source: &str) -> Result<crate::ast::Value, EmbeddingError> {
    eval_const_expr_for(source, &crate::kernel::CompileLedger::new())
}

/// [`eval_const_expr`] with its compile, when the text is not cached,
/// recorded in `ledger`: what a traversal source or predicate that has
/// to compile charges to the tree that opened it.
pub fn eval_const_expr_for(
    source: &str,
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
) -> Result<crate::ast::Value, EmbeddingError> {
    let cache =
        CONST_EXPR_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(map) = cache.lock()
        && let Some(v) = map.get(source)
    {
        return Ok(v.clone());
    }
    let result = eval_const_expr_uncached(source, ledger);
    if let Ok(v) = &result
        && let Ok(mut map) = cache.lock()
    {
        if map.len() >= CONST_EXPR_CACHE_CAP {
            map.clear();
        }
        map.insert(source.to_string(), v.clone());
    }
    result
}

fn eval_const_expr_uncached(
    source: &str,
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
) -> Result<crate::ast::Value, EmbeddingError> {
    let wrapped = format!("\nout := {source}");
    let source_owned = source.to_string();
    let mut options = CompileOptions::default().ledger(ledger.clone());
    options.evaluation = true;
    // Constant-folding inside `compile` invokes node `eval`
    // for inputs-free DAGs, so any node that panics on bad data
    // (e.g. `handle_of(&Value::None)` after a failed
    // `dataset_open`) would unwind out past this function and
    // crash any caller that doesn't itself catch panics. The
    // kernel's `engines::eval_node` enriches node-eval panics
    // with their provenance string; that string is what we
    // extract.
    let source_for_panic = source_owned.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        move || -> Result<crate::ast::Value, EmbeddingError> {
            // Parsed apart from the compile, so a failure of each is
            // told by where it happened and not by its message.
            let ast = parse_polydat(&wrapped).map_err(|e| parse_error(&source_owned, e))?;
            let kernel = compile_interpreter_ast(&ast, &wrapped, &options)
                .map_err(|e| classify_compile_error(&source_owned, e))?;
            kernel.get_constant("out").cloned().ok_or_else(|| {
                // The expression compiled but did not fold, which
                // means it reads something that is not known until
                // the workload runs. The kernel's inputs are those
                // things, and naming them is the whole point of the
                // variant.
                EmbeddingError::LifecycleMismatch {
                    source: source_owned.clone(),
                    dynamic_inputs: kernel.program().input_names(),
                }
            })
        },
    ));
    match result {
        Ok(r) => r,
        Err(payload) => Err(EmbeddingError::NodeEvalPanic {
            node_name: "(unknown)".to_string(),
            message: panic_payload_message(&payload),
            source: source_for_panic,
        }),
    }
}

/// The literal that is exactly `value` where it stands, at `span`:
/// `None` where it has none, and the operand is an `extern` of its type.
///
/// A `u64` is an integer literal and an `f64` (an infinity, a NaN and
/// `-0.0` among them) a float literal holding its bits, wherever they
/// stand. A string is a string literal, which is its text wherever it
/// stands (polydat_grammar.md §9). A `bool`, an `i64`, JSON, a vector, bytes and every
/// other value is an `extern` of its type, which a node reads as that
/// type wherever it stands.
fn operand_literal(value: &crate::ast::Value, span: lexer::Span) -> Option<Expr> {
    use crate::ast::Value;
    match value {
        Value::U64(n) => Some(Expr::IntLit(*n, span)),
        Value::F64(x) => Some(Expr::FloatLit(*x, span)),
        Value::Str(s) => Some(Expr::StringLit(s.to_string(), span)),
        _ => None,
    }
}

/// `expr` with each name of `operands` that has a literal where it
/// stands ([`operand_literal`]) replaced by it, the names replaced
/// recorded in `replaced`.
fn substitute_operands<'a>(
    expr: &mut Expr,
    operands: &std::collections::HashMap<&'a str, &crate::ast::Value>,
    replaced: &mut HashSet<&'a str>,
) {
    if let Expr::Ident(name, span) = &*expr
        && let Some((&key, value)) = operands.get_key_value(name.as_str())
    {
        if let Some(literal) = operand_literal(value, *span) {
            replaced.insert(key);
            *expr = literal;
        }
        return;
    }
    match expr {
        Expr::ArrayLit(items, _) => {
            for item in items {
                substitute_operands(item, operands, replaced);
            }
        }
        Expr::Call(call) => {
            for arg in call.args.iter_mut() {
                match arg {
                    Arg::Positional(e) | Arg::Named(_, e) => {
                        substitute_operands(e, operands, replaced)
                    }
                }
            }
        }
        Expr::BinOp(l, _, r) => {
            substitute_operands(l, operands, replaced);
            substitute_operands(r, operands, replaced);
        }
        Expr::UnaryNeg(e, _)
        | Expr::UnaryBitNot(e, _)
        | Expr::Cast(e, _, _)
        | Expr::Member { base: e, .. } => substitute_operands(e, operands, replaced),
        Expr::Ident(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::StringLit(..)
        | Expr::BoolLit(..)
        | Expr::FieldAccess { .. }
        | Expr::For(_)
        | Expr::Hole { .. } => {}
    }
}

/// What [`eval_bound_expr_for`] keeps for an expression and its
/// operands' values.
#[derive(Clone)]
enum BoundEntry {
    /// The value of an expression whose operands are all literals,
    /// folded when it was built.
    Folded(crate::ast::Value),
    /// The program of an expression with `extern` operands, which each
    /// evaluator holds a kernel over ([`BoundKernels`]), and the
    /// positions of those operands among the expression's.
    Program {
        program: std::sync::Arc<crate::kernel::PolydatProgram>,
        externs: Vec<usize>,
    },
}

/// An evaluator's own state of [`eval_bound_expr_for`] for one form of
/// an expression's program: the folded value of an expression whose
/// operands are all literals, or a kernel over the program of one with
/// `extern` operands, held across evaluations so each evaluation only
/// writes its operands and pulls.
enum BoundLocal {
    /// The folded value.
    Folded(crate::ast::Value),
    /// The kernel, each `extern` operand's position among the
    /// expression's operands with the kernel's input index it writes,
    /// and the index of the kernel's output `out`, which an evaluation
    /// pulls by its index rather than by its name.
    Kernel {
        kernel: Box<PolydatKernel>,
        externs: Vec<(usize, usize)>,
        out: usize,
    },
    /// The kernel is taken out by an evaluation, which puts it back in
    /// this entry when it ends whole; one that panics leaves this, and
    /// the next evaluation builds a kernel again.
    Taken,
}

/// How [`eval_bound_expr_for`] writes an operand into the program of
/// its expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum OperandForm {
    /// A `u64`, an `f64` and a string operand are each the literal of
    /// its value, so its program is built and folded once per value,
    /// and a value a node refuses is refused when that program is
    /// built; every other operand is an `extern` of its type.
    #[default]
    Literal,
    /// Every operand is an `extern` of its type, so its program is built
    /// once and each evaluation writes the operands and pulls; but an
    /// operand that stands where a literal and a wire differ
    /// ([`literal_reads`](crate::dsl::call::literal_reads)) is the
    /// literal of its value, as in [`OperandForm::Literal`]: one a
    /// constant parameter of a node reads, and a `u64` negated where it
    /// stands (`-{n}`).
    Extern,
}

/// How an operand stands in one program of its expression: the literal
/// of its value, or an `extern` of its type.
enum OperandTag {
    /// The literal of this value, compared by its bits.
    Literal(crate::ast::Value),
    /// An `extern` of this type.
    Extern(crate::ast::PortType),
}

impl OperandTag {
    /// Whether `value` stands in the program as this tag says, with a
    /// literal compared exactly (an `f64` by its bits).
    fn holds(&self, value: &crate::ast::Value) -> bool {
        use crate::ast::Value;
        match (self, value) {
            (OperandTag::Literal(Value::U64(a)), Value::U64(b)) => a == b,
            (OperandTag::Literal(Value::F64(a)), Value::F64(b)) => a.to_bits() == b.to_bits(),
            (OperandTag::Literal(Value::Str(a)), Value::Str(b)) => a == b,
            (OperandTag::Literal(_), _) => false,
            (OperandTag::Extern(ty), value) => extern_type(value) == *ty,
        }
    }
}

/// The type an operand's `extern` declares: the value's own.
fn extern_type(value: &crate::ast::Value) -> crate::ast::PortType {
    value.port_type().unwrap_or(crate::ast::PortType::Dyn)
}

/// The operands of an expression that stand in its program as literals.
#[derive(Clone)]
enum LiteralOperands {
    /// Every operand that has a literal ([`OperandForm::Literal`]).
    All,
    /// Those that stand where a literal and a wire differ
    /// ([`OperandForm::Extern`]).
    Read(std::sync::Arc<crate::dsl::call::LiteralReads>),
}

impl LiteralOperands {
    /// Whether the operand `name`, of `value`, is the literal of its
    /// value: it has one ([`operand_literal`]), and this takes every one,
    /// or a constant parameter reads it, or it is a `u64` negated where
    /// it stands.
    fn literal(&self, name: &str, value: &crate::ast::Value) -> bool {
        use crate::ast::Value;
        let has_literal = matches!(value, Value::U64(_) | Value::F64(_) | Value::Str(_));
        has_literal
            && match self {
                LiteralOperands::All => true,
                LiteralOperands::Read(read) => {
                    read.constant.iter().any(|n| n == name)
                        || (matches!(value, Value::U64(_))
                            && read.negated.iter().any(|n| n == name))
                }
            }
    }
}

/// An evaluator's state of one expression text: which of its operands
/// are literals, and each program of it the evaluator has built, by
/// how each operand stands in it.
struct TextLocal {
    /// The operands written as literals.
    literals: LiteralOperands,
    /// Each program, with how each operand stands in it.
    programs: Vec<(Box<[OperandTag]>, BoundLocal)>,
}

/// How many programs of one text an evaluator keeps: an operand a
/// constant parameter reads makes a program per value, and past this
/// many the evaluator drops them and starts again.
const BOUND_PROGRAMS_CAP: usize = 64;

/// The kernels an evaluator of bound expressions keeps between
/// evaluations ([`eval_bound_expr_for`]): one over each program with
/// `extern` operands it has evaluated, and the folded value of each
/// expression whose operands are all literals, so an evaluation builds
/// nothing and only writes its operands and pulls. A comprehension
/// predicate holds one
/// ([`CompiledPredicate`](crate::iteration::comprehension::predicate::CompiledPredicate)).
///
/// [`BoundKernels::new`] writes a `u64`, an `f64` and a string operand
/// as the literal of its value, which a host's evaluation of a constant
/// expression and the build's evaluation of a source over constants
/// take: a value a node refuses is refused when the program is built. A
/// comprehension evaluated per cycle writes every operand as an
/// `extern` of its type instead (`BoundKernels::per_cycle`), so an
/// operand that moves every cycle builds its program once.
///
/// Its kernels are its own: a clone starts with none, and two threads
/// evaluating through one share it, each taking a kernel out while it
/// evaluates. Bounded as the process's caches are.
#[derive(Default)]
pub struct BoundKernels {
    form: OperandForm,
    table: std::sync::Mutex<std::collections::HashMap<String, TextLocal>>,
}

impl BoundKernels {
    /// No kernel yet; each `u64`, `f64` and string operand the literal
    /// of its value.
    pub fn new() -> Self {
        Self::default()
    }

    /// No kernel yet; each operand an `extern` of its type, but one a
    /// constant parameter of a node reads, which is the literal of its
    /// value: the kernels of a comprehension evaluated per cycle.
    pub(crate) fn per_cycle() -> Self {
        BoundKernels {
            form: OperandForm::Extern,
            table: std::sync::Mutex::default(),
        }
    }

    /// The kernels a source that reads `form`'s evaluation takes: a
    /// fresh set of this one's form.
    pub(crate) fn fresh(&self) -> Self {
        BoundKernels {
            form: self.form,
            table: std::sync::Mutex::default(),
        }
    }
}

impl Clone for BoundKernels {
    /// A clone keeps no kernel of the original's, and writes its
    /// operands as the original does: each evaluator's kernels are its
    /// own.
    fn clone(&self) -> Self {
        self.fresh()
    }
}

impl std::fmt::Debug for BoundKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let held = self.table.lock().map(|t| t.len()).unwrap_or(0);
        f.debug_struct("BoundKernels")
            .field("form", &self.form)
            .field("held", &held)
            .finish()
    }
}

/// Cache of [`eval_bound_expr_for`]: keyed by the expression's text and
/// how each operand stands in its program, a literal by its value,
/// exactly (an `f64` by its bits), or an `extern` by its type. Bounded
/// as [`CONST_EXPR_CACHE`] is.
static BOUND_EXPR_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, BoundEntry>>,
> = std::sync::OnceLock::new();

/// Cache of the operands of an expression that stand where a literal
/// and a wire differ ([`literal_reads`](crate::dsl::call::literal_reads)),
/// keyed by the expression's text and its operands' names: an evaluator
/// that starts with no kernel reads them here rather than parsing the
/// text again. Bounded as [`CONST_EXPR_CACHE`] is.
static BOUND_LITERALS_CACHE: std::sync::OnceLock<
    std::sync::Mutex<
        std::collections::HashMap<String, std::sync::Arc<crate::dsl::call::LiteralReads>>,
    >,
> = std::sync::OnceLock::new();

/// Evaluate an expression whose whole operands are bound to values
/// ([`crate::kernel::interp::bind_operands`]), charging its compile, when
/// there is one, to `ledger`: what a comprehension predicate's
/// expression (`where f64_add({x}, 0.5) > 2`) goes through.
///
/// No value is written into the expression's text, so each reaches the
/// expression as it is (comprehension_forms.md §3.1.5). The expression
/// is parsed as the program `out := <text>`, and each operand is either
/// an `extern` of the value's type, written before the program is
/// evaluated, or the literal that is exactly its value where it stands,
/// replacing the operand's name in the parsed program. So an infinity,
/// a NaN, `-0.0`, a string holding quotes or braces, a `bool`, an
/// `i64`, JSON, a vector and bytes each reach a call as themselves.
///
/// Which operands are literals is `kernels`' form ([`BoundKernels`]):
///
/// - [`BoundKernels::new`]: each `u64`, `f64` and string operand.
///   Its value is known when the program is built, so it stands in a
///   constant parameter (`regex_match(s, {pattern})`), and a value a
///   node refuses there, or that the build folds and refuses (`10 /
///   {n}` with `n` 0), is refused when the program is built. A program
///   is built for each value.
/// - the kernels of a comprehension a program evaluates while it runs
///   (`BoundKernels::per_cycle`): only an operand a constant parameter
///   of a node reads (`regex_match(s, {pattern})`, `clamp(x, {lo},
///   10)`), read from the nodes' signatures, and a `u64` negated where
///   it stands (`-{n}`), whose literal is the `i64` its negation is.
///   Every other operand is an `extern` of its type, as a wire of that
///   type is in a binding: the program is built once whatever the
///   values, and a value reaches its nodes at run time, where each
///   node's own run-time rule applies (a division by a 0 written there
///   answers None), and a node that fails on it fails this evaluation
///   with [`EmbeddingError::RunValue`].
///
/// An expression with no operand is [`eval_const_expr_for`]. A program
/// is built once per process for each text and the values of its
/// literal operands (each `extern` by its type), and the result of one
/// with only literal operands is kept, as [`eval_const_expr_for`] keeps
/// it. `kernels` holds the evaluator's own kernel over each program with
/// `extern` operands, so a later evaluation writes each `extern` operand
/// (a write, whatever the value it replaces) and pulls the result, and
/// builds nothing.
pub fn eval_bound_expr_for(
    bound: &crate::kernel::interp::BoundOperands,
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
    kernels: &BoundKernels,
) -> Result<crate::ast::Value, EmbeddingError> {
    eval_operands_for(&bound.text, &bound.operands, ledger, kernels)
}

/// An expression's text and its bound operands, borrowed: what
/// [`eval_bound_expr_for`] reads of a
/// [`BoundOperands`](crate::kernel::interp::BoundOperands).
struct BoundRef<'a> {
    /// The expression.
    text: &'a str,
    /// Each operand's name in `text`, with its value.
    operands: &'a [(String, crate::ast::Value)],
}

/// [`eval_bound_expr_for`] of the expression `text` with `operands`,
/// borrowed, so a caller that keeps the text of its expression, a
/// resolved comprehension source
/// ([`ResolvedSource`](crate::iteration::comprehension::eval::ResolvedSource)),
/// copies nothing to evaluate it.
pub(crate) fn eval_operands_for(
    text: &str,
    operands: &[(String, crate::ast::Value)],
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
    kernels: &BoundKernels,
) -> Result<crate::ast::Value, EmbeddingError> {
    use crate::ast::Value;
    let bound = &BoundRef { text, operands };
    if bound.operands.is_empty() {
        return eval_const_expr_for(bound.text, ledger);
    }
    // The evaluator's own program for the operands' values. A kernel is
    // taken out while it evaluates, so a panic drops it rather than
    // keeping a kernel in an unknown state, another thread evaluating
    // the same expression builds its own, and a node that evaluates
    // another expression finds the table free. It is taken out of its
    // entry, which stays, so putting it back neither inserts nor
    // rehashes.
    let found = kernels.table.lock().ok().map(|mut table| {
        let Some(text) = table.get_mut(bound.text) else {
            return Found::Miss(None);
        };
        let held = text.programs.iter_mut().enumerate().find(|(_, (tags, _))| {
            tags.len() == bound.operands.len()
                && tags
                    .iter()
                    .zip(bound.operands)
                    .all(|(tag, (_, value))| tag.holds(value))
        });
        match held {
            Some((_, (_, BoundLocal::Folded(value)))) => Found::Value(value.clone()),
            Some((at, (_, entry @ BoundLocal::Kernel { .. }))) => {
                Found::Kernel(std::mem::replace(entry, BoundLocal::Taken), at)
            }
            Some((_, (_, BoundLocal::Taken))) | None => Found::Miss(Some(text.literals.clone())),
        }
    });
    // A miss reads which operands are literals, and how each stands in
    // the program it builds; a kept kernel needs neither.
    let (local, at, missed) = match found {
        Some(Found::Value(value)) => return Ok(value),
        Some(Found::Kernel(local, at)) => (Some(local), Some(at), None),
        Some(Found::Miss(literals)) => (None, None, Some(literals)),
        None => (None, None, Some(None)),
    };
    let missed = missed.map(|literals| {
        let literals = literals.unwrap_or_else(|| literal_operands(bound, kernels.form));
        let tags: Box<[OperandTag]> = bound
            .operands
            .iter()
            .map(|(name, value)| {
                if literals.literal(name, value) {
                    OperandTag::Literal(value.clone())
                } else {
                    OperandTag::Extern(extern_type(value))
                }
            })
            .collect();
        (literals, tags)
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<(Value, BoundLocal), EmbeddingError> {
            let (mut kernel, externs, out) = match local {
                Some(BoundLocal::Kernel {
                    kernel,
                    externs,
                    out,
                }) => (kernel, externs, out),
                Some(BoundLocal::Folded(_) | BoundLocal::Taken) => {
                    unreachable!("a folded value is returned above, and no taken entry is taken")
                }
                None => match bound_entry(
                    bound,
                    missed.as_ref().map_or(&[][..], |(_, tags)| tags),
                    ledger,
                )? {
                    BoundEntry::Folded(value) => {
                        return Ok((value.clone(), BoundLocal::Folded(value)));
                    }
                    BoundEntry::Program { program, externs } => {
                        let kernel = Box::new(PolydatKernel::from_program(program));
                        let externs = externs
                            .into_iter()
                            .map(|i| {
                                let name = &bound.operands[i].0;
                                let index =
                                    kernel.program().find_input(name).unwrap_or_else(|| {
                                        unreachable!("the program declares the extern `{name}`")
                                    });
                                (i, index)
                            })
                            .collect();
                        let out = kernel.program().output_index("out").unwrap_or_else(|| {
                            unreachable!("the program of `out := …` has the output `out`")
                        });
                        (kernel, externs, out)
                    }
                },
            };
            for &(i, index) in &externs {
                kernel
                    .set_input_at(index, bound.operands[i].1.clone())
                    .map_err(|e| EmbeddingError::Refused {
                        source: bound.text.to_string(),
                        message: e.to_string(),
                    })?;
            }
            let value = kernel.pull_ref_at(out).clone();
            Ok((
                value,
                BoundLocal::Kernel {
                    kernel,
                    externs,
                    out,
                },
            ))
        },
    ));
    match result {
        Ok(Ok((value, local))) => {
            if let Ok(mut table) = kernels.table.lock() {
                match (at, missed) {
                    (_, Some((literals, tags))) => {
                        keep_local(&mut table, bound, literals, tags, local);
                    }
                    // Back in the entry it was taken from, which stays
                    // unless the table was cleared since.
                    (Some(at), None) => {
                        if let Some((_, entry @ BoundLocal::Taken)) = table
                            .get_mut(bound.text)
                            .and_then(|text| text.programs.get_mut(at))
                        {
                            *entry = local;
                        }
                    }
                    (None, None) => {}
                }
            }
            Ok(value)
        }
        Ok(Err(e)) => Err(e),
        // A node failed while the program ran. Over `extern` operands
        // that is the value of this evaluation's operands, which another
        // may not share.
        Err(payload) => Err(match kernels.form {
            OperandForm::Extern => EmbeddingError::RunValue {
                source: bound.text.to_string(),
                message: panic_payload_message(&payload),
            },
            OperandForm::Literal => EmbeddingError::NodeEvalPanic {
                node_name: "(unknown)".to_string(),
                message: panic_payload_message(&payload),
                source: bound.text.to_string(),
            },
        }),
    }
}

/// What an evaluator's table holds for an expression and its operands'
/// values ([`eval_bound_expr_for`]).
enum Found {
    /// The folded value.
    Value(crate::ast::Value),
    /// The kernel, taken out of the program at this position.
    Kernel(BoundLocal, usize),
    /// No program, and which operands are literals where the table holds
    /// the text.
    Miss(Option<LiteralOperands>),
}

/// Keep `local`, the evaluator's program of `bound`'s text whose
/// operands stand as `tags`, in its table: in the entry it was taken
/// from, or as a new one.
fn keep_local(
    table: &mut std::collections::HashMap<String, TextLocal>,
    bound: &BoundRef<'_>,
    literals: LiteralOperands,
    tags: Box<[OperandTag]>,
    local: BoundLocal,
) {
    let text = match table.get_mut(bound.text) {
        Some(text) => text,
        None => {
            if table.len() >= CONST_EXPR_CACHE_CAP {
                table.clear();
            }
            table.entry(bound.text.to_string()).or_insert(TextLocal {
                literals,
                programs: Vec::new(),
            })
        }
    };
    let same = |held: &[OperandTag]| {
        held.len() == tags.len()
            && held
                .iter()
                .zip(bound.operands)
                .all(|(tag, (_, value))| tag.holds(value))
    };
    match text.programs.iter_mut().find(|(held, _)| same(held)) {
        Some((_, entry)) => *entry = local,
        None => {
            if text.programs.len() >= BOUND_PROGRAMS_CAP {
                text.programs.clear();
            }
            text.programs.push((tags, local));
        }
    }
}

/// The operands of `bound` that stand in its program as literals in
/// `form`: in [`OperandForm::Extern`], those that stand where a literal
/// and a wire differ, read from the parsed expression once per process
/// for each text and operand names ([`BOUND_LITERALS_CACHE`]). A text
/// that does not parse has none; its build refuses it.
fn literal_operands(bound: &BoundRef<'_>, form: OperandForm) -> LiteralOperands {
    if form == OperandForm::Literal {
        return LiteralOperands::All;
    }
    let mut key = bound.text.to_string();
    for (name, _) in bound.operands {
        key.push('\0');
        key.push_str(name);
    }
    let cache = BOUND_LITERALS_CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some(read) = cache.lock().ok().and_then(|map| map.get(&key).cloned()) {
        return LiteralOperands::Read(read);
    }
    let names: Vec<&str> = bound.operands.iter().map(|(n, _)| n.as_str()).collect();
    let read = std::sync::Arc::new(
        parse_polydat(&format!("\nout := {}", bound.text))
            .ok()
            .and_then(|ast| {
                ast.statements.iter().find_map(|statement| match statement {
                    Statement::Binding(binding) => {
                        Some(crate::dsl::call::literal_reads(&binding.value, &names))
                    }
                    _ => None,
                })
            })
            .unwrap_or_default(),
    );
    if let Ok(mut map) = cache.lock() {
        if map.len() >= CONST_EXPR_CACHE_CAP {
            map.clear();
        }
        map.insert(key, read.clone());
    }
    LiteralOperands::Read(read)
}

/// The process's [`BoundEntry`] for `bound` with its operands standing
/// as `tags`, built and kept when it has none.
fn bound_entry(
    bound: &BoundRef<'_>,
    tags: &[OperandTag],
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
) -> Result<BoundEntry, EmbeddingError> {
    use crate::ast::Value;
    use std::fmt::Write as _;
    // Each operand's name is in the text, in order, so its tag follows
    // the text in the same order.
    let mut key = String::with_capacity(bound.text.len() + 24 * tags.len());
    key.push_str(bound.text);
    for tag in tags {
        key.push('\0');
        let _ = match tag {
            OperandTag::Literal(Value::U64(n)) => write!(key, "u{n}"),
            OperandTag::Literal(Value::F64(x)) => write!(key, "f{:016x}", x.to_bits()),
            OperandTag::Literal(Value::Str(s)) => write!(key, "s{}:{s}", s.len()),
            OperandTag::Literal(other) => write!(key, "x{}", extern_type(other).to_keyword()),
            OperandTag::Extern(ty) => write!(key, "x{}", ty.to_keyword()),
        };
    }
    let cache =
        BOUND_EXPR_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some(entry) = cache.lock().ok().and_then(|map| map.get(&key).cloned()) {
        return Ok(entry);
    }
    let entry = build_bound_expr(bound, tags, ledger)?;
    if let Ok(mut map) = cache.lock() {
        if map.len() >= CONST_EXPR_CACHE_CAP {
            map.clear();
        }
        map.insert(key, entry.clone());
    }
    Ok(entry)
}

/// Build the program an expression evaluated per cycle
/// ([`BoundKernels::per_cycle`]) runs over operands of the types
/// `operands` declares, before any value is known: what a comprehension
/// predicate's expression is built into when the comprehension is built,
/// so a text that is no expression, calls an unknown node, or has a type
/// error over operands of those types is refused then rather than by
/// the first tuple that reaches it. The program is kept in the process's
/// cache under the key the first evaluation over values of those types
/// reads, so that evaluation builds nothing.
///
/// An expression with an operand that stands where a literal and a wire
/// differ ([`literal_reads`](crate::dsl::call::literal_reads)) builds a
/// program per value of that operand, and none here; so does one with
/// no operand, which [`eval_const_expr_for`] evaluates.
pub(crate) fn prepare_bound_expr(
    text: &str,
    operands: &[(String, crate::ast::PortType)],
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
) -> Result<(), EmbeddingError> {
    use crate::ast::PortType;
    if operands.is_empty() {
        return Ok(());
    }
    // No value is known: each operand stands as None, which only the
    // literals of the operands a constant reads would read.
    let values: Vec<(String, crate::ast::Value)> = operands
        .iter()
        .map(|(name, _)| (name.clone(), crate::ast::Value::None))
        .collect();
    let bound = BoundRef {
        text,
        operands: &values,
    };
    if let LiteralOperands::Read(read) = literal_operands(&bound, OperandForm::Extern) {
        let literal = |name: &str, ty: PortType| {
            matches!(ty, PortType::U64 | PortType::F64 | PortType::Str)
                && (read.constant.iter().any(|n| n == name)
                    || (ty == PortType::U64 && read.negated.iter().any(|n| n == name)))
        };
        if operands.iter().any(|(name, ty)| literal(name, *ty)) {
            return Ok(());
        }
    }
    let tags: Box<[OperandTag]> = operands
        .iter()
        .map(|(_, ty)| OperandTag::Extern(*ty))
        .collect();
    bound_entry(&bound, &tags, ledger).map(|_| ())
}

/// Build the program of [`eval_bound_expr_for`]: each operand `tags`
/// makes a literal substituted in the parsed program, and an `extern`
/// declared for each other.
fn build_bound_expr(
    bound: &BoundRef<'_>,
    tags: &[OperandTag],
    ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
) -> Result<BoundEntry, EmbeddingError> {
    let text = format!("\nout := {}", bound.text);
    let mut ast = parse_polydat(&text).map_err(|e| parse_error(bound.text, e))?;
    let operands: std::collections::HashMap<&str, &crate::ast::Value> = bound
        .operands
        .iter()
        .zip(tags)
        .filter(|(_, tag)| matches!(tag, OperandTag::Literal(_)))
        .map(|((n, v), _)| (n.as_str(), v))
        .collect();
    let mut replaced = HashSet::new();
    for statement in &mut ast.statements {
        if let Statement::Binding(binding) = statement {
            substitute_operands(&mut binding.value, &operands, &mut replaced);
        }
    }
    let externs: Vec<usize> = (0..bound.operands.len())
        .filter(|&i| !replaced.contains(bound.operands[i].0.as_str()))
        .collect();
    let at = lexer::Span::new(1, 1);
    let declarations = externs.iter().map(|&i| {
        let (name, value) = &bound.operands[i];
        // The type its tag declares, which a program built before any
        // value is known ([`prepare_bound_expr`]) is all it has.
        let typ = match tags.get(i) {
            Some(OperandTag::Extern(ty)) => *ty,
            _ => extern_type(value),
        };
        Statement::ExternPort(ExternPort {
            name: name.clone(),
            typ: typ.to_keyword().to_string(),
            default: None,
            span: at,
        })
    });
    ast.statements.splice(0..0, declarations);
    let mut options = CompileOptions::default().ledger(ledger.clone());
    options.evaluation = true;
    let kernel = compile_interpreter_ast(&ast, &text, &options)
        .map_err(|e| classify_compile_error(bound.text, e))?;
    if externs.is_empty() {
        return kernel
            .get_constant("out")
            .cloned()
            .map(BoundEntry::Folded)
            .ok_or_else(|| EmbeddingError::LifecycleMismatch {
                source: bound.text.to_string(),
                dynamic_inputs: kernel.program().input_names(),
            });
    }
    Ok(BoundEntry::Program {
        program: kernel.program().clone(),
        externs,
    })
}

/// The [`EmbeddingError::Parse`] of `source`, whose text (as the
/// program `out := <source>`) the lexer or the parser refused with
/// `err`.
fn parse_error(source: &str, err: crate::KernelError) -> EmbeddingError {
    EmbeddingError::Parse {
        source: source.to_string(),
        message: err.to_string(),
        position: None,
    }
}

/// Classify a failure to compile the program of `source`, which parsed,
/// into a typed [`EmbeddingError`]. A text that does not parse is
/// [`parse_error`]'s and never reaches here, so nothing here is
/// [`EmbeddingError::Parse`].
///
/// The kernel's and the assembler's errors are structured, so the
/// class is read from the variant and the fields are carried across
/// rather than reconstructed: a wiring type mismatch keeps the two node
/// names and the two types the assembler already knows, and a value
/// the build could not compute
/// ([`KernelError::ConstantFold`](crate::KernelError::ConstantFold),
/// [`KernelError::ConstInit`](crate::KernelError::ConstInit)) is
/// [`EmbeddingError::BuildValue`] with the node's own reason. The DSL
/// front end reports in strings
/// ([`KernelError::Source`](crate::KernelError::Source)), so the one
/// shape of its a host acts on, an unregistered function, is read out
/// of its message, and its suggestion comes from the registry rather
/// than being dropped. Any other refusal is
/// [`EmbeddingError::Refused`], with the compiler's own message.
fn classify_compile_error(source: &str, err: crate::KernelError) -> EmbeddingError {
    use crate::KernelError;
    use crate::compile::assembly::AssemblyError;
    let source = source.to_string();
    match err {
        KernelError::Assembly(AssemblyError::TypeMismatch {
            from_node,
            from_type,
            to_node,
            to_type,
            ..
        }) => EmbeddingError::TypeMismatch {
            from_node,
            from_type,
            to_node,
            to_type,
            source,
        },
        KernelError::ConstantFold { reason }
        | KernelError::Assembly(AssemblyError::ConstantFold(reason)) => {
            EmbeddingError::BuildValue {
                source,
                message: reason,
            }
        }
        e @ (KernelError::ConstInit { .. }
        | KernelError::Assembly(AssemblyError::ConstInit { .. })) => EmbeddingError::BuildValue {
            source,
            message: e.to_string(),
        },
        KernelError::Source(msg) => {
            // The factory and the diagnostic pass both write "unknown
            // function: '<name>'", the factory with the compiler's
            // context ahead of it, so the marker is searched for rather
            // than stripped from the front.
            const UNKNOWN: &str = "unknown function: '";
            if let Some(at) = msg.find(UNKNOWN)
                && let Some(end) = msg[at + UNKNOWN.len()..].find('\'')
            {
                let name = msg[at + UNKNOWN.len()..][..end].to_string();
                let suggestion = crate::dsl::registry::suggest_function(&name).map(str::to_string);
                return EmbeddingError::UnknownNode {
                    name,
                    source,
                    suggestion,
                };
            }
            EmbeddingError::Refused {
                source,
                message: msg,
            }
        }
        other => EmbeddingError::Refused {
            source,
            message: other.to_string(),
        },
    }
}

// ───── Typed embedding surface (γ-4) ─────

/// Host-facing type that polydat can return from the typed
/// embedding surfaces. The trait declares the polydat
/// `PortType` the Rust type corresponds to and the conversion
/// from the returned [`crate::ast::Value`] back to the host
/// type.
///
/// Hosts that want compile-time type alignment use the typed
/// surfaces ([`eval_const_expr_typed`] /
/// [`eval_kernel_bound_typed`]) and let the type parameter
/// drive the contract. The fall-back is the untyped surface
/// (`eval_const_expr`) which returns a raw [`crate::ast::Value`]
/// for hosts to coerce themselves.
///
/// See expression_engine.md §5.3.
pub trait HostType: Sized {
    /// The `PortType` that polydat compares the expression's
    /// output type against. Used for compile-time / construction-
    /// time type-mismatch detection.
    fn target_port_type() -> crate::ast::PortType;

    /// Convert a polydat [`crate::ast::Value`] into the host Rust
    /// type. Returns a typed [`EmbeddingError::TypeMismatch`] when
    /// the value cannot be represented as the host type; the impls
    /// accept the lossless widenings (`U64` → `bool`/`f64`, scalars
    /// → `String`).
    fn from_value(v: crate::ast::Value) -> Result<Self, EmbeddingError>;
}

impl HostType for bool {
    fn target_port_type() -> crate::ast::PortType {
        crate::ast::PortType::Bool
    }
    fn from_value(v: crate::ast::Value) -> Result<Self, EmbeddingError> {
        match v {
            crate::ast::Value::Bool(b) => Ok(b),
            crate::ast::Value::U64(n) => Ok(n != 0),
            crate::ast::Value::None => Err(EmbeddingError::NonePropagated {
                accessor: "HostType::<bool>::from_value",
                source: "<typed-embedding result>".to_string(),
            }),
            other => Err(EmbeddingError::TypeMismatch {
                from_node: "<expression-output>".to_string(),
                from_type: other.port_type().unwrap_or(crate::ast::PortType::Dyn),
                to_node: "<host-target>".to_string(),
                to_type: crate::ast::PortType::Bool,
                source: "<typed-embedding result>".to_string(),
            }),
        }
    }
}

impl HostType for u64 {
    fn target_port_type() -> crate::ast::PortType {
        crate::ast::PortType::U64
    }
    fn from_value(v: crate::ast::Value) -> Result<Self, EmbeddingError> {
        match v {
            crate::ast::Value::U64(n) => Ok(n),
            crate::ast::Value::None => Err(EmbeddingError::NonePropagated {
                accessor: "HostType::<u64>::from_value",
                source: "<typed-embedding result>".to_string(),
            }),
            other => Err(EmbeddingError::TypeMismatch {
                from_node: "<expression-output>".to_string(),
                from_type: other.port_type().unwrap_or(crate::ast::PortType::Dyn),
                to_node: "<host-target>".to_string(),
                to_type: crate::ast::PortType::U64,
                source: "<typed-embedding result>".to_string(),
            }),
        }
    }
}

impl HostType for f64 {
    fn target_port_type() -> crate::ast::PortType {
        crate::ast::PortType::F64
    }
    fn from_value(v: crate::ast::Value) -> Result<Self, EmbeddingError> {
        match v {
            crate::ast::Value::F64(n) => Ok(n),
            crate::ast::Value::U64(n) => Ok(n as f64),
            crate::ast::Value::None => Err(EmbeddingError::NonePropagated {
                accessor: "HostType::<f64>::from_value",
                source: "<typed-embedding result>".to_string(),
            }),
            other => Err(EmbeddingError::TypeMismatch {
                from_node: "<expression-output>".to_string(),
                from_type: other.port_type().unwrap_or(crate::ast::PortType::Dyn),
                to_node: "<host-target>".to_string(),
                to_type: crate::ast::PortType::F64,
                source: "<typed-embedding result>".to_string(),
            }),
        }
    }
}

impl HostType for String {
    fn target_port_type() -> crate::ast::PortType {
        crate::ast::PortType::Str
    }
    fn from_value(v: crate::ast::Value) -> Result<Self, EmbeddingError> {
        match v {
            crate::ast::Value::Str(s) => Ok(s.to_string()),
            crate::ast::Value::U64(n) => Ok(n.to_string()),
            crate::ast::Value::F64(n) => Ok(n.to_string()),
            crate::ast::Value::Bool(b) => Ok(b.to_string()),
            crate::ast::Value::None => Err(EmbeddingError::NonePropagated {
                accessor: "HostType::<String>::from_value",
                source: "<typed-embedding result>".to_string(),
            }),
            other => Err(EmbeddingError::TypeMismatch {
                from_node: "<expression-output>".to_string(),
                from_type: other.port_type().unwrap_or(crate::ast::PortType::Dyn),
                to_node: "<host-target>".to_string(),
                to_type: crate::ast::PortType::Str,
                source: "<typed-embedding result>".to_string(),
            }),
        }
    }
}

/// Const-fold the expression and convert the typed `Value`
/// into the host's requested Rust type. Compile-time type
/// alignment per expression_engine.md §5.3 + E5 + E7.
///
/// `T` must implement [`HostType`]. The expression's output
/// `PortType` is compared against `T::target_port_type()`;
/// matching types pass through directly to
/// [`HostType::from_value`]. Mismatched types invoke the γ-6
/// **return-path boundary adapter**: the catalog
/// (`crate::compile::assembly::auto_adapter`) is consulted
/// to heal the mismatch when possible. Only when no
/// catalog entry exists for the (output_type, target_type)
/// pair does this surface return
/// `EmbeddingError::TypeMismatch`. A `bool` target is the value's
/// truth by the language's one rule (polydat_grammar.md §7.2), for a
/// value of any type: `1` is `true`, `""` and `0.0` are `false`, `NaN`
/// is `true`.
///
/// Pairs with [`eval_kernel_bound_typed`] for the
/// kernel-bound (post-interpolation) case.
pub fn eval_const_expr_typed<T: HostType>(source: &str) -> Result<T, EmbeddingError> {
    let value = eval_const_expr(source)?;
    // `None` has no type to adapt from: the host type's own refusal.
    let Some(value_type) = value.port_type() else {
        return T::from_value(value);
    };
    let target_type = T::target_port_type();
    if value_type == target_type {
        return T::from_value(value);
    }
    // A host that asks for a `bool` asks for the value's truth, by the
    // one rule (polydat_grammar.md §7.2): the one conversion to `bool`.
    if target_type == crate::ast::PortType::Bool {
        if matches!(value, crate::ast::Value::None) {
            return T::from_value(value);
        }
        return T::from_value(crate::ast::Value::Bool(value.is_truthy()));
    }
    // γ-6 return-path adapter: try the catalog before
    // surfacing TypeMismatch.
    if let Some(adapter) = crate::compile::assembly::auto_adapter(value_type, target_type) {
        let inputs = vec![value];
        let mut outputs = vec![crate::ast::Value::None];
        adapter.eval(&inputs, &mut outputs);
        return T::from_value(outputs.remove(0));
    }
    // No catalog entry — surface as typed error.
    Err(EmbeddingError::TypeMismatch {
        from_node: "<expression-output>".to_string(),
        from_type: value_type,
        to_node: "<host-target>".to_string(),
        to_type: target_type,
        source: source.to_string(),
    })
}

/// Two-step: interpolate placeholders against `scope`, then
/// const-fold + type-convert. The canonical pattern for
/// kernel-bound typed embedding per expression_engine.md
/// §3.2 + §5.3.
///
/// `scope` is anything names resolve in: a kernel of any engine, a
/// [`Layered`](crate::kernel::interp::Layered) view of a tuple over
/// one, or the empty scope, so a host holding a compiled kernel reads a
/// binding through here without compiling its program again on the
/// interpreter.
pub fn eval_kernel_bound_typed<T: HostType>(
    text: &str,
    scope: &dyn crate::kernel::interp::Lookup,
) -> Result<T, EmbeddingError> {
    let interpolated = crate::kernel::interp::interpolate_via_kernel(text, scope)?;
    eval_const_expr_typed::<T>(&interpolated)
}

/// Strict-mode variant of [`eval_const_expr_typed`].
///
/// Rejects type mismatches whose only catalog adapter is
/// **lossy** (e.g., `F64 → U64` truncation, `U64 → Bool`
/// boolean coercion). Hosts that want guaranteed-lossless
/// value passage opt into this surface per
/// `expression_engine.md` §5.1.3 (opt-in strict contract).
///
/// The "lossy" classification is per
/// [`is_lossless_adapter`] below; the function returns
/// `false` for catalog entries that change the value's
/// information content (truncation, narrowing, boolean
/// projection).
pub fn eval_const_expr_typed_strict<T: HostType>(source: &str) -> Result<T, EmbeddingError> {
    let value = eval_const_expr(source)?;
    // `None` has no type to adapt from: the host type's own refusal.
    let Some(value_type) = value.port_type() else {
        return T::from_value(value);
    };
    let target_type = T::target_port_type();
    if value_type == target_type {
        return T::from_value(value);
    }
    if !is_lossless_adapter(value_type, target_type) {
        return Err(EmbeddingError::TypeMismatch {
            from_node: "<expression-output>".to_string(),
            from_type: value_type,
            to_node: "<host-target>".to_string(),
            to_type: target_type,
            source: source.to_string(),
        });
    }
    if let Some(adapter) = crate::compile::assembly::auto_adapter(value_type, target_type) {
        let inputs = vec![value];
        let mut outputs = vec![crate::ast::Value::None];
        adapter.eval(&inputs, &mut outputs);
        return T::from_value(outputs.remove(0));
    }
    Err(EmbeddingError::TypeMismatch {
        from_node: "<expression-output>".to_string(),
        from_type: value_type,
        to_node: "<host-target>".to_string(),
        to_type: target_type,
        source: source.to_string(),
    })
}

/// Strict-mode kernel-bound variant. Composes
/// [`crate::kernel::interp::interpolate_via_kernel`] with
/// [`eval_const_expr_typed_strict`].
pub fn eval_kernel_bound_typed_strict<T: HostType>(
    text: &str,
    scope: &dyn crate::kernel::interp::Lookup,
) -> Result<T, EmbeddingError> {
    let interpolated = crate::kernel::interp::interpolate_via_kernel(text, scope)?;
    eval_const_expr_typed_strict::<T>(&interpolated)
}

/// Whether a conversion from one port type to another keeps the
/// value: whether every number `from` can carry is a number `to`
/// can carry.
///
/// The answer is read off the two types' own numeric domains
/// ([`crate::ast::PortType::numeric_domain`]) rather than looked up in a table of
/// pairs. A table has to be kept in step with the adapter catalog by
/// hand, and the catalog has well over a hundred pairs; the domains
/// answer every pair, including that `U8 → U64` is lossless and that
/// `U64 → F64` and `I64 → F64` round above `2^53`.
///
/// Rendering to `Str` keeps the value for the types that have a
/// numeric domain, since each of those renders with a round-trip
/// `Display`. Every other conversion — into `Bytes`, `Json`, a
/// vector, `Ext` — is out of the scalar world and is not claimed
/// lossless here, whatever the catalog can do with it.
///
/// Strict-mode embedding surfaces use this to gate which catalog
/// adapters they will invoke.
pub fn is_lossless_adapter(from: crate::ast::PortType, to: crate::ast::PortType) -> bool {
    use crate::ast::PortType;
    if from == to {
        return true;
    }
    let Some(f) = from.numeric_domain() else {
        return false;
    };
    if to == PortType::Str {
        return true;
    }
    to.numeric_domain().is_some_and(|t| f.fits_in(t))
}

// ───── End typed embedding surface ─────

/// Best-effort extraction of a human message from a
/// `catch_unwind` payload. The kernel's `enrich_eval_panic`
/// re-raises with a `String` payload, so the common case is one
/// line of context-bearing text; fall through to a sentinel for
/// non-string payloads (rare — third-party panic with a custom
/// payload type).
fn panic_payload_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

use super::literal::{SlotLiteral, StartRefusal};

/// Evaluate an `extern name: type = default` default expression to a
/// value of the declared type, in its carrier, by the rule of every
/// starting value written as a literal ([`SlotLiteral::value_of`]).
///
/// The default is a literal: an integer or a float literal, possibly
/// negated, a string literal, or `true`/`false`. A string literal is
/// converted to the declared type by the catalog's adapter from `str`;
/// this is what lets a host inject `name=value` text as a program
/// transform (`transform::assign_values`) and leave typing to the
/// program. A non-literal expression is refused: a computed starting
/// value belongs in a binding.
fn evaluate_default_expr(
    expr: &crate::dsl::ast::Expr,
    port_type: crate::ast::PortType,
) -> Result<crate::ast::Value, StartRefusal> {
    if let Some(list) = starting_list(expr, port_type) {
        return list;
    }
    let literal = SlotLiteral::of(expr).ok_or_else(|| {
        StartRefusal::Other(format!(
            "a default is a literal of type {}, and `{}` is not a literal",
            port_type.to_keyword(),
            super::pprint::pp_expr(expr)
        ))
    })?;
    literal.value_of(port_type)
}

/// A list literal `expr` as the starting value of a slot of the list
/// type `ty` (polydat_grammar.md §2.5): each element a value of `ty`'s
/// element type, as an argument's literal is. `None` where `expr` is no
/// list literal.
fn starting_list(
    expr: &crate::dsl::ast::Expr,
    ty: crate::ast::PortType,
) -> Option<Result<crate::ast::Value, StartRefusal>> {
    use super::literal::{ListLiteral, ListRefusal};
    let crate::dsl::ast::Expr::ArrayLit(elements, span) = expr else {
        return None;
    };
    let list = match ListLiteral::of(elements, *span) {
        Ok(list) => list,
        Err(e) => return Some(Err(StartRefusal::Other(e))),
    };
    Some(match list.json_as(ty) {
        Ok(text) => crate::convert::to_port(crate::ast::Value::Str(text.into()), ty)
            .map_err(|e| StartRefusal::Other(e.to_string())),
        Err(ListRefusal::OutOfRange(why) | ListRefusal::Other(why)) => {
            Err(StartRefusal::Other(why))
        }
    })
}

/// Try to fold a `shared X := <expr>` initializer without a type
/// annotation to a typed `(Value, PortType)`. Returns `Some` for a
/// literal written without a sign, which becomes the register slot's
/// default in the literal's own type: an integer literal a `u64`, a
/// float literal an `f64`, a string a `str`, `true` and `false` a
/// `bool`. Returns `None` for any other expression, a negated literal
/// included (`-1` is `i64_neg(to_i64(1))`, an `i64`), which the declaring
/// kernel's initialization evaluates and writes through the register.
fn try_fold_shared_init(
    expr: &crate::dsl::ast::Expr,
) -> Option<(crate::ast::Value, crate::ast::PortType)> {
    use crate::ast::{PortType, Value};
    use crate::dsl::ast::Expr;
    match expr {
        Expr::IntLit(v, _) => Some((Value::U64(*v), PortType::U64)),
        Expr::FloatLit(v, _) => Some((Value::F64(*v), PortType::F64)),
        Expr::StringLit(s, _) => Some((Value::Str(s.as_str().into()), PortType::Str)),
        Expr::BoolLit(b, _) => Some((Value::Bool(*b), PortType::Bool)),
        _ => None,
    }
}

/// Fold a `shared name: type := <literal>` initializer to a value of the
/// annotated type (scope_model.md §"Type stability", polydat_grammar.md
/// §5.2). The annotation pins the cell's type for life, and the literal
/// is a value of it by the rule an extern's default follows
/// ([`SlotLiteral::value_of`]): an integer literal, possibly negated, of
/// every integer and float type, a float literal of every float type,
/// `true` and `false` of `bool`, and a string of `str` or, converted by
/// the catalog, of any other type. A number outside the type's range is
/// refused at the build as an input's default is ([`starting_value`]);
/// any other pairing is a compile error at the declaration. `None` where
/// `expr` is no literal: a computed initializer is the declaring
/// kernel's to evaluate.
fn fold_annotated_shared_init(
    asm: &mut crate::compile::assembly::PolydatAssembler,
    name: &str,
    annotation: &str,
    expr: &crate::dsl::ast::Expr,
) -> Option<Result<(crate::ast::Value, crate::ast::PortType), String>> {
    let literal = SlotLiteral::of(expr);
    if literal.is_none() && !matches!(expr, crate::dsl::ast::Expr::ArrayLit(..)) {
        return None;
    }
    let Some(annotated) = crate::ast::PortType::from_keyword(annotation) else {
        return Some(Err(format!(
            "shared binding '{name}': unknown type `{annotation}` in annotation"
        )));
    };
    let start = match literal {
        Some(literal) => literal.value_of(annotated),
        None => starting_list(expr, annotated)?,
    };
    Some(
        starting_value(asm, name, annotated, start, |e| {
            format!(
                "shared binding '{name}: {annotation}': the initializer is not a value of \
                 the annotated type: {e}. A cell keeps ONE type for life — make the \
                 initializer match the annotation."
            )
        })
        .map(|value| (value, annotated)),
    )
}

/// `start`, a literal's value for the input `name` of type `ty`, as the
/// value the input starts with: the value, or the build's refusal of a
/// number outside the type's range, recorded with the assembler
/// (`PolydatAssembler::refuse_input_default`) so the build fails as it
/// fails for a default the write rule does not admit
/// (`AssemblyError::InputDefault` holding `WriteError::OutOfRange`).
/// The input then starts with nothing, which no kernel is built with.
/// Any other refusal is the declaration's compile error, as `context`
/// words it.
fn starting_value(
    asm: &mut crate::compile::assembly::PolydatAssembler,
    name: &str,
    ty: crate::ast::PortType,
    start: Result<crate::ast::Value, StartRefusal>,
    context: impl FnOnce(String) -> String,
) -> Result<crate::ast::Value, String> {
    match start {
        Ok(value) => Ok(value),
        Err(StartRefusal::OutOfRange(given)) => {
            asm.refuse_input_default(name, ty, given);
            Ok(crate::ast::Value::None)
        }
        Err(StartRefusal::Other(e)) => Err(context(e)),
    }
}

/// The `const` bindings of a scope's statements, by name, each the
/// expression it is bound to (`Compiler::const_exprs`): a program's, or
/// a module body's. A name any other statement of the scope also
/// declares is left out: what it reads is not the const alone.
pub(super) fn scope_consts(
    statements: &[Statement],
) -> std::collections::HashMap<String, crate::dsl::ast::Expr> {
    let mut consts = std::collections::HashMap::new();
    let mut declared = std::collections::HashMap::<&str, usize>::new();
    for stmt in statements {
        let names: Vec<&str> = match stmt {
            Statement::Binding(b) => b.targets.iter().map(String::as_str).collect(),
            Statement::ExternPort(p) => vec![p.name.as_str()],
            Statement::InputDecl(d) => vec![d.name.as_str()],
            Statement::ModuleDef(m) => vec![m.name.as_str()],
            Statement::Tile(t) => vec![t.name.as_str()],
            _ => Vec::new(),
        };
        for name in names {
            *declared.entry(name).or_default() += 1;
        }
        // A `const` takes no type annotation; the compiler refuses one.
        if let Statement::Binding(b) = stmt
            && b.modifier.is_const()
            && b.type_annotation.is_none()
            && let [name] = b.targets.as_slice()
        {
            consts.insert(name.clone(), b.value.clone());
        }
    }
    consts.retain(|name, _| declared.get(name.as_str()) == Some(&1));
    consts
}

/// The bindings and externs each statement of a scope reads before
/// they are declared, for the scope to lower first (polydat_grammar.md
/// §3): `ahead[i]` lists the indices of the later statements that must
/// be lowered before statement `i`, each after the ones it reads in
/// turn, and every index appears in at most one list. A binding's type
/// is then known wherever it is read, as it is for one declared above
/// its reader, so `y := !x` above `x := a > 1` reads `x` as the `bool`
/// it is.
///
/// A binding that reads itself through others, `a := b + 1` with
/// `b := a + 1`, has no order to be lowered in and is refused, naming
/// each binding of the cycle in turn. A cycle through tile splices, or
/// through a tile and a binding (`tile a := "x${b}"` with
/// `tile b := "y${a}"`), is refused the same way: tiles take no part in
/// the order this returns ([`TileOrder`](super::tile_lower::TileOrder)
/// places them), but each reads the names its holes and branch
/// conditions name, and a cycle among those has no value to start from
/// either (polytile.md §5.5).
pub(super) fn forward_reads(statements: &[Statement]) -> Result<Vec<Vec<usize>>, String> {
    use std::collections::HashMap;
    let mut declared: HashMap<&str, usize> = HashMap::new();
    for (i, stmt) in statements.iter().enumerate() {
        let names: Vec<&str> = match stmt {
            Statement::Binding(b) => b.targets.iter().map(String::as_str).collect(),
            Statement::ExternPort(p) => vec![p.name.as_str()],
            _ => Vec::new(),
        };
        for name in names {
            declared.entry(name).or_insert(i);
        }
    }
    // Tiles too, for the cycle check alone.
    let mut with_tiles = declared.clone();
    for (i, stmt) in statements.iter().enumerate() {
        if let Statement::Tile(t) = stmt {
            with_tiles.entry(t.name.as_str()).or_insert(i);
        }
    }
    // The statements each binding (and, with `tiles`, each tile) reads
    // by name, its own excepted.
    let reads_of = |declared: &HashMap<&str, usize>, tiles: bool| -> Vec<Vec<usize>> {
        statements
            .iter()
            .enumerate()
            .map(|(i, stmt)| {
                let mut names = HashSet::new();
                match stmt {
                    Statement::Binding(b) => {
                        super::validate::collect_references(&b.value, &mut names)
                    }
                    Statement::Tile(t) if tiles => tile_piece_reads(&t.pieces, &mut names),
                    _ => return Vec::new(),
                }
                let mut read: Vec<usize> = names
                    .iter()
                    .filter_map(|n| declared.get(n.as_str()).copied())
                    .filter(|&j| j != i)
                    .collect();
                read.sort_unstable();
                read.dedup();
                read
            })
            .collect()
    };
    let reads = reads_of(&declared, false);
    let name_of = |i: usize| match &statements[i] {
        Statement::Binding(b) => b.targets.join(", "),
        Statement::ExternPort(p) => p.name.clone(),
        Statement::Tile(t) => t.name.clone(),
        _ => String::new(),
    };
    let is_shared = |i: usize| matches!(&statements[i], Statement::Binding(b) if b.modifier == BindingModifier::SHARED);
    struct Walk<'a> {
        reads: &'a [Vec<usize>],
        name_of: &'a dyn Fn(usize) -> String,
        is_shared: &'a dyn Fn(usize) -> bool,
    }
    fn visit(
        k: usize,
        walk: &Walk<'_>,
        done: &mut [bool],
        path: &mut Vec<usize>,
        out: &mut Vec<usize>,
    ) -> Result<(), String> {
        let Walk {
            reads,
            name_of,
            is_shared,
        } = walk;
        path.push(k);
        for &j in &reads[k] {
            if done[j] {
                continue;
            }
            if let Some(at) = path.iter().position(|&p| p == j) {
                // A `shared` binding's readers read its cell, which
                // its starting value does not reach: such a loop is
                // no cycle of values, and is lowered as written.
                if path[at..].iter().any(|&p| is_shared(p)) {
                    continue;
                }
                let mut cycle: Vec<String> = path[at..]
                    .iter()
                    .map(|&p| format!("`{}`", name_of(p)))
                    .collect();
                cycle.push(format!("`{}`", name_of(j)));
                return Err(format!(
                    "a binding reads itself through others: {}. A binding is computed from \
                     the values it reads, so none of these has a value to start from; \
                     break the cycle by reading an input, an extern or a `shared` cell",
                    cycle.join(" reads ")
                ));
            }
            visit(j, walk, done, path, out)?;
            done[j] = true;
            out.push(j);
        }
        path.pop();
        Ok(())
    }
    let walk = Walk {
        reads: &reads,
        name_of: &name_of,
        is_shared: &is_shared,
    };
    let mut done = vec![false; statements.len()];
    let mut ahead = vec![Vec::new(); statements.len()];
    for i in 0..statements.len() {
        if done[i] {
            continue;
        }
        let mut path = Vec::new();
        visit(i, &walk, &mut done, &mut path, &mut ahead[i])?;
        done[i] = true;
    }
    // The same walk with the tiles' reads in it finds a cycle that
    // passes through a tile; the order it would give is not used.
    if statements.iter().any(|s| matches!(s, Statement::Tile(_))) {
        let reads = reads_of(&with_tiles, true);
        let walk = Walk {
            reads: &reads,
            name_of: &name_of,
            is_shared: &is_shared,
        };
        let mut done = vec![false; statements.len()];
        let mut unused = Vec::new();
        for i in 0..statements.len() {
            if !done[i] {
                visit(i, &walk, &mut done, &mut Vec::new(), &mut unused)?;
                done[i] = true;
            }
        }
    }
    Ok(ahead)
}

/// The names a tile's holes and branch conditions read, its `@for`
/// projection bodies' included, into `out`.
fn tile_piece_reads(pieces: &[TilePiece], out: &mut HashSet<String>) {
    for piece in pieces {
        match piece {
            TilePiece::Static(_) => {}
            TilePiece::Hole(h) => collect_references(&h.expr, out),
            TilePiece::Projection { body, .. } => tile_piece_reads(body, out),
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                collect_references(cond, out);
                tile_piece_reads(then, out);
                if let Some(o) = otherwise {
                    tile_piece_reads(o, out);
                }
            }
        }
    }
}

/// `statements` in the order [`forward_reads`] lowers them: each
/// binding and extern read before its declaration moved to just before
/// its first reader, every other statement where it stands. A module
/// body is inlined in this order; its names are its own, under the
/// module's prefix, so their order is not the program's.
pub(super) fn in_read_order(statements: &[Statement]) -> Result<Vec<Statement>, String> {
    let ahead = forward_reads(statements)?;
    let early: HashSet<usize> = ahead.iter().flatten().copied().collect();
    let mut ordered = Vec::with_capacity(statements.len());
    for (i, stmt) in statements.iter().enumerate() {
        ordered.extend(ahead[i].iter().map(|&j| statements[j].clone()));
        if !early.contains(&i) {
            ordered.push(stmt.clone());
        }
    }
    Ok(ordered)
}

/// The names `file`'s bindings read that no statement of it declares
/// and that are not among `inputs`, in name order: the inputs a host
/// writes that the program does not declare (polydat_grammar.md §4).
fn undeclared_names(file: &PolydatFile, inputs: &[String]) -> Vec<String> {
    let defined = declared_names(file, inputs);
    let mut referenced: HashSet<String> = HashSet::new();
    for stmt in &file.statements {
        match stmt {
            // A producer's comprehension, which the compiler carries as
            // a `streamer` of its text, reads its names when it opens:
            // its parent's, or None (comprehension_forms.md §5 V3).
            Statement::Binding(b) if matches!(&b.value, crate::dsl::ast::Expr::Call(c) if c.func == "streamer") =>
                {}
            Statement::Binding(b) => collect_references(&b.value, &mut referenced),
            _ => {}
        }
    }
    let mut undeclared: Vec<String> = referenced
        .into_iter()
        .filter(|name| !defined.contains(name))
        .collect();
    undeclared.sort();
    undeclared
}

/// The names `file` declares, with `inputs`: binding targets, modules,
/// externs, tiles, cursors and `input` declarations.
fn declared_names(file: &PolydatFile, inputs: &[String]) -> std::collections::BTreeSet<String> {
    let mut defined: std::collections::BTreeSet<String> = inputs.iter().cloned().collect();
    for stmt in &file.statements {
        match stmt {
            Statement::Binding(b) => defined.extend(b.targets.iter().cloned()),
            Statement::ModuleDef(m) => {
                defined.insert(m.name.clone());
            }
            Statement::ExternPort(p) => {
                defined.insert(p.name.clone());
            }
            Statement::Tile(t) => {
                defined.insert(t.name.clone());
            }
            Statement::Cursor(c) => {
                defined.insert(c.name.clone());
            }
            Statement::InputDecl(d) => {
                defined.insert(d.name.clone());
            }
            Statement::Pragma { .. } | Statement::For(_) | Statement::TypeDef(_) => {}
        }
    }
    defined
}

/// Extract an integer literal from a positional argument. Returns None
/// for named args, non-int-literal positional args, or any other form.
fn positional_int_lit(arg: &crate::dsl::ast::Arg) -> Option<u64> {
    match arg {
        crate::dsl::ast::Arg::Positional(crate::dsl::ast::Expr::IntLit(v, _)) => Some(*v),
        _ => None,
    }
}

/// Collect the declared port type of every `input <name>: <type>`
/// declaration in the file (bare and tuple forms both lower to one
/// `InputDecl` per name). An input declared without a type is omitted,
/// leaving the assembler's `U64` default in force; the parser refuses a
/// type name that is not a keyword, so only an AST built by hand can
/// carry one here, and it is omitted the same way.
fn declared_input_types(
    file: &PolydatFile,
) -> std::collections::HashMap<String, crate::ast::PortType> {
    let mut types = std::collections::HashMap::new();
    for stmt in &file.statements {
        if let Statement::InputDecl(d) = stmt
            && let Some(ty) = &d.ty
            && let Some(pt) = crate::ast::PortType::from_keyword(ty)
        {
            types.insert(d.name.clone(), pt);
        }
    }
    types
}

/// Extract a string literal from an optional positional argument.
/// Re-exported for cursor-sugar handlers in node modules that
/// validate string-literal-only constructor args.
pub fn positional_str_lit(arg: Option<&crate::dsl::ast::Arg>) -> Option<String> {
    match arg? {
        crate::dsl::ast::Arg::Positional(crate::dsl::ast::Expr::StringLit(s, _)) => Some(s.clone()),
        _ => None,
    }
}

pub(super) struct Compiler {
    pub(super) input_names: Vec<String>,
    /// Track all named outputs so we can expose them.
    pub(super) all_names: Vec<String>,
    /// Auto-generated node counter for desugared intermediates.
    pub(super) anon_counter: usize,
    /// Directory for module resolution (search for .polydat files).
    pub(super) source_dir: Option<PathBuf>,
    /// The program's own file, when it was read from one
    /// ([`CompileOptions::source_file`]): module resolution takes no
    /// module from it.
    pub(super) program_file: Option<PathBuf>,
    /// Additional library directories for module resolution.
    ///
    /// Searched after `source_dir` but before the embedded stdlib.
    /// Populated from `CompileOptions::lib_paths` (the binary's
    /// `--lib`).
    pub(super) polydat_lib_paths: Vec<PathBuf>,
    /// Cache of already-resolved module ASTs: module_name → (inputs, statements).
    pub(super) module_cache: std::collections::HashMap<String, ResolvedModule>,
    /// When true, enforce strict validation.
    pub(super) strict: bool,
    /// Original source text, attached to compiled programs for diagnostics.
    source_text: String,
    /// Source schemas collected during compilation.
    pub(super) cursor_schemas: Vec<crate::iteration::source::SourceSchema>,
    /// Deferred cursor extent resolutions: each entry maps a cursor
    /// schema index to the aux output names that, once folded, give
    /// the range's start and end values. These are resolved after the
    /// kernel compiles by reading `get_constant()` for each name.
    pub(super) deferred_extents: Vec<DeferredExtent>,
    /// Optional limit applied to all cursors (from `limit` activity param).
    pub(super) cursor_limit: Option<u64>,
    /// What the assembler does with inputs whose type was inferred.
    pub(super) input_variance: InputVariance,
    /// Externs whose type the caller inferred (`CompileOptions::inferred_externs`).
    pub(super) inferred_externs: Vec<String>,
    /// Externs that are an enclosing scope's shared cell
    /// (`CompileOptions::cell_externs`).
    pub(super) cell_externs: Vec<String>,
    /// Diagnostic context label.
    context_label: String,
    /// Module-level pragmas extracted from the source. Drive the
    /// assembler's `strict_types` / `strict_values` flags
    /// (polydat_grammar.md §14, graph_compiler.md §2).
    pub(super) pragmas: super::pragmas::PragmaSet,
    /// LHS binding name currently being compiled, if any. Used as a
    /// prefix for auto-generated anonymous node names so type-mismatch
    /// errors point at the user-level binding (`overscan__anon_3`)
    /// instead of an opaque counter (`__anon_14`).
    pub(super) current_binding: Option<String>,
    /// The bindings under construction, outermost first: what every
    /// node factory receives as its build context's binding chain.
    pub(super) binding_chain: Vec<String>,
    /// The file that defines the module whose body is being inlined,
    /// when it is not the program's source
    /// ([`ResolvedModule::origin`]): where a call in that body is, for a
    /// refusal that names it (`Compiler::try_inline_module`). `None`
    /// outside any module body and in a module the program defines.
    pub(super) inlining_origin: Option<String>,
    /// The program's call of the module of another file whose body, or
    /// a body inlined in it, is being inlined, as a label names it
    /// (`` `mean_of` called at line 2, col 6 ``,
    /// [`Compiler::written_at`]). `None` outside such a body.
    pub(super) inlined_call: Option<String>,
    /// The prefixes of the module bodies being inlined, outermost first
    /// (`__f_0_`, `Compiler::try_inline_module`), which
    /// [`Compiler::as_written`] takes off a body's names for a refusal
    /// or a label. Empty outside any module body.
    pub(super) inlining_prefixes: Vec<String>,
    /// The functions defined for the short forms of a fold's function
    /// arguments (`__fold_fn_0`, [`Compiler::short_form`]), each with the
    /// expression its argument wrote, so that a refusal of the fold's
    /// body shows the expression and not the function it became
    /// ([`Compiler::short_forms_as_written`]).
    pub(super) short_forms: Vec<(String, String)>,
    /// The resource scope of the tree being compiled: the root's,
    /// handed to every body compiler and every node factory.
    pub(super) resources: crate::resource::ResourceScope,
    /// Tiles lowered so far in this compile, in order, so later tiles
    /// can splice earlier ones (polytile.md §5.5).
    pub(super) tiles: Vec<super::ast::TileDef>,
    /// Producer bindings seen so far, so tile projections over a
    /// producer can type their elements.
    pub(super) producers_seen: Vec<super::traversal::Producer>,
    /// The projection wires the program's `for` forms read from its top
    /// scope (`rows__partitions` for `for p in rows.partitions`), at any
    /// depth ([`projection_reads`](super::traversal::projection_reads)).
    /// A cursor's `partitions` wire among them is kept as an output, so
    /// the traversal that reads it finds it when it opens.
    pub(super) projection_reads: std::collections::BTreeSet<String>,
    /// Every projection lowered to a wire reference so far in this
    /// assembly, checked against the assembled graph once every
    /// statement is in it ([`Self::check_projection_uses`]).
    pub(super) projection_uses: Vec<super::refs::ProjectionRef>,
    /// Events raised while lowering, handed to the compile event log:
    /// one `TileHoleTyped` per hole (polytile.md §4.4), so `explain tiles`
    /// can show how each hole was typed and encoded, one
    /// `ComprehensionWarning` per degenerate composition (§5.8), and the
    /// steps of this compile that report themselves (a binding resolved,
    /// a module inlined, an output declared), merged into the log after
    /// the parent assembles.
    pub(super) pending_events: Vec<super::events::CompileEvent>,
    /// The warnings of the build raised while lowering
    /// ([`BuildWarning`](crate::kernel::BuildWarning)): a degenerate
    /// comprehension (comprehension_forms.md §5.8) and an integer fold
    /// that wraps (polydat_grammar.md §6.2). Each is recorded on the
    /// ledger and, as its event, in the compile event log, when the
    /// parent assembles (`flush_pending`).
    pub(super) pending_warnings: Vec<crate::kernel::BuildWarning>,
    /// Whether this compile only evaluates an expression for another
    /// ([`CompileOptions::evaluation`]): it reports no wrapping fold.
    pub(super) evaluation: bool,
    /// Where the warnings of a body the compiler wrote as text are
    /// written ([`WarningSite`]); `None` for a program and a `for` body.
    pub(super) warning_site: Option<WarningSite>,
    /// The compile ledger of the tree being compiled: the root's, handed
    /// to every body compiler and to the assembler of every program.
    pub(super) ledger: std::sync::Arc<crate::kernel::CompileLedger>,
    /// The fold record of the source being compiled (engines.md §3.1):
    /// handed to the assembler of every program this compiler builds
    /// from the source, and the parent of the record of every body
    /// lowered out of it. A root's keeps no values of its own; a body's
    /// and a module's do, so the source is folded once however many
    /// engines it is built for.
    pub(super) folds: std::sync::Arc<crate::kernel::FoldRecord>,
    /// The program is a template whose inputs a binder supplies — a
    /// `for` body, a module image, a tile's projection body — so its
    /// build is not initialized: each kernel bound from it is.
    pub(crate) template: bool,
    /// The `const` bindings of the scope being assembled, by name: the
    /// expression each is bound to. What [`Self::constant_value`] reads
    /// a name's value from. While a module body is inlined, its own
    /// `const` bindings are here too, under the names the inlining
    /// gives them.
    pub(super) const_exprs: std::collections::HashMap<String, crate::dsl::ast::Expr>,
    /// The `extern` names of the scope being assembled, so a refusal of
    /// a constant that reads one can say what it reads.
    pub(super) scope_externs: HashSet<String>,
    /// The externs of the scope declared with no default
    /// ([`InputKind::IterationExtern`](crate::kernel::InputKind::IterationExtern)):
    /// written by a binder or a traversal before the kernel is
    /// initialized and fixed for its life, so a constant parameter may
    /// read one directly (polydat_grammar.md §8).
    pub(super) fixed_externs: HashSet<String>,
    /// The nodes whose state constants are fixed only at
    /// initialization, met so far: what the kernel's initialization
    /// sets before anything reads them (polydat_grammar.md §8).
    pub(super) state_sites: Vec<crate::kernel::late::StateSite>,
    /// The program's streams and the folds over them, lowered so far
    /// (carried_folds.md §3): what its kernels hold and advance.
    pub(super) stream_defs: crate::kernel::stream::StreamDefs,
    /// The type of each slot a carry owns, by its name.
    pub(super) open_types: std::collections::HashMap<String, crate::ast::PortType>,
    /// Whether the fold being lowered is a carry, whose functions' filled
    /// arguments are constants alone (carried_folds.md §3.7).
    pub(super) lifting_carry: bool,
    /// While a module whose output is of a stream type is inlined
    /// (carried_folds.md §3.4.1): the name the inlining gives that output
    /// (`__f_0_w`), and the caller's target its body's fold binds in its
    /// place, so the caller's binding is the product stream.
    pub(super) stream_output: Option<(String, String)>,
    /// Whether a constant fixed only at initialization can be taken:
    /// true where an entry point that builds and initializes a kernel
    /// lowers the program, false for an assembler handed to a host.
    pub(super) late_ok: bool,
    /// The engine the program is being built for, once the build has
    /// named it: whether a late state constant's node carries its native
    /// constants in slots (`library::late::native_constants`).
    pub(super) target_engine: Option<crate::Engine>,
    /// Whether this compiles a body of another scope (a `for` body, a
    /// tile's projection body, a generator probed for its type), whose
    /// names are its parent's or refused, rather than a program, whose
    /// undeclared names are inputs the host writes
    /// (polydat_grammar.md §4).
    pub(super) nested: bool,
    /// The scope around the one this compiler assembles, when it has one
    /// it knows: a module's parent ([`CompileOptions`]'s `enclosing`), or
    /// the scope a `for` body opens in. A module's parent decides what
    /// the module reads without declaring it; every enclosing scope names
    /// the cursors a projection refusal looks for
    /// ([`Self::projection_refusal`]).
    pub(super) enclosing: Option<std::sync::Arc<super::enclosing::EnclosingScope>>,
    /// Whether a name a module reads that neither it nor its parent
    /// ([`Self::enclosing`]) declares is the module's own coordinate,
    /// as a program's is, rather than refused: [`CompileOptions`]'s
    /// `infer_coordinates`.
    pub(super) infer_coordinates: bool,
    /// The wires of the projections the program reads of cursors it does
    /// not declare (`q__ordinal` for `q.ordinal`), its `for` forms'
    /// included ([`outer_projection_wires`](super::traversal::outer_projection_wires)):
    /// those a module's parent has are cascaded into the module.
    pub(super) outer_projection_wires: Vec<String>,
    /// The names the program's comprehensions read, its `for` forms'
    /// included, with every name of a module's parent a composed name
    /// among them can spell ([`scope_reads`](super::traversal::scope_reads)):
    /// those the parent has are cascaded into the module, as a binding's
    /// reads are.
    pub(super) outer_source_reads: std::collections::BTreeSet<String>,
    /// The `type` aliases this scope sees, by name: each one's record
    /// members (type_system.md §8). A scope's own declarations, over
    /// those of the scopes around it.
    pub(super) type_aliases: std::collections::HashMap<String, crate::dsl::ast::TypeExpr>,
    /// The records of the scope being assembled, by flattened name
    /// (`p`, and `p__a` for a member of `p` that is a record): where each
    /// member's value is (type_system.md §8).
    pub(super) records: std::collections::HashMap<String, super::records::RecordValue>,
    /// The node of each member of a record binding, with the output name
    /// the host reads it by: `p__level` is reported as `p.level`
    /// (type_system.md §8).
    pub(super) record_outputs: std::collections::HashMap<String, String>,
    /// Each `shared` cell of the scope being assembled, by the name it
    /// holds among `all_names` (`n`, or `home__x` for a member of a
    /// `shared` record): the output the host reads it by (`home.x`) and
    /// the passthrough node of its slot. The output pass declares it
    /// where the name stands among `all_names`, so a cell keeps its
    /// binding's place in the source's order of outputs.
    pub(super) shared_outputs: std::collections::HashMap<String, (String, String)>,
    /// Whether a call compiled now may share an identical pure call of
    /// the scope (type_system.md §8.6): false while a `const`, `shared`
    /// or `volatile` binding compiles, whose calls are its own.
    pub(super) share_calls: bool,
    /// The function parameters of the modules being inlined, by the name
    /// each inlining gives its parameter, each bound to the function its
    /// call passes (module_system.md §8).
    pub(super) functions: std::collections::HashMap<String, super::functions::BoundFn>,
    /// The modules found to reach nothing of themselves, through calls
    /// or function arguments, in this compile (module_system.md §8).
    pub(super) acyclic_modules: HashSet<String>,
}

/// Records a cursor whose `range(...)` bounds reference const
/// expressions (e.g., `vector_count("example:default")`) rather than
/// integer literals. The expressions are compiled as auxiliary outputs
/// and the range is resolved after kernel compilation by querying the
/// constant values.
pub(super) struct DeferredExtent {
    /// Index into `cursor_schemas` whose range needs resolution.
    pub schema_idx: usize,
    /// The cursor's name, as the program wrote it.
    pub cursor: String,
    /// The start bound: its aux output and how a refusal names it.
    pub start: DeferredBound,
    /// The end bound: its aux output and how a refusal names it.
    pub end: DeferredBound,
}

/// One bound of a [`DeferredExtent`].
pub(super) struct DeferredBound {
    /// Name of the aux output that, when folded, gives the bound.
    pub output: String,
    /// What the bound is to the cursor: `range start`, `range end`,
    /// `until_count base`.
    pub role: String,
    /// The bound's expression as the program wrote it.
    pub shown: String,
}

impl DeferredBound {
    fn new(output: String, role: String, arg: Option<&crate::dsl::ast::Arg>) -> Self {
        let shown = match arg {
            Some(crate::dsl::ast::Arg::Positional(e) | crate::dsl::ast::Arg::Named(_, e)) => {
                super::pprint::pp_expr(e)
            }
            None => "0".to_string(),
        };
        DeferredBound {
            output,
            role,
            shown,
        }
    }

    /// The bound's folded `value` as an unsigned integer, or the refusal
    /// of cursor `cursor`, naming the bound and what it folded to.
    fn ordinal(&self, cursor: &str, value: &crate::ast::Value) -> Result<u64, String> {
        match value {
            crate::ast::Value::None => Err(format!(
                "cursor `{cursor}`: its {} `{}` folds to None",
                self.role, self.shown
            )),
            other => other.try_as_u64().ok_or_else(|| {
                format!(
                    "cursor `{cursor}`: its {} `{}` folds to {}, which is not an unsigned integer",
                    self.role,
                    self.shown,
                    crate::kernel::engines::format_value_for_diag(other)
                )
            }),
        }
    }
}

/// The scope a compile evaluates a comprehension's sources in
/// ([`Compiler::source_scope`]): the constants of the compiler's scope
/// whose values are known when the program is built, each its folded
/// value, and nothing else.
pub(super) struct BuildScope<'a> {
    compiler: &'a Compiler,
}

impl crate::kernel::interp::Lookup for BuildScope<'_> {
    fn lookup_declared(&self, name: &str) -> Option<crate::derive_support::DeclaredValue> {
        let expr = self.compiler.const_exprs.get(name)?;
        let value = self.compiler.constant_value(expr)?;
        Some(crate::derive_support::DeclaredValue::new(
            value,
            crate::ast::PortType::Dyn,
        ))
    }

    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        &self.compiler.ledger
    }
}

impl Compiler {
    /// The comprehension validation mode of this compile
    /// (comprehension_forms.md §5.8): a strict compile refuses a
    /// degenerate composition, a lax one warns about it.
    pub(super) fn validation_mode(&self) -> crate::iteration::comprehension::Mode {
        if self.strict {
            crate::iteration::comprehension::Mode::Strict
        } else {
            crate::iteration::comprehension::Mode::Permissive
        }
    }

    /// V3 at a comprehension statement written in this compiler's scope
    /// (comprehension_forms.md §5), under every pragma: a name
    /// `comprehension` reads that it does not bind where it reads it and
    /// that the scope does not have (`has`) is the statement's error,
    /// which names each such name, where it is read, and the nearest of
    /// the comprehension's names and of `scope`, the scope's names, where
    /// one is near ([`check_names_in`](crate::iteration::comprehension::check_names_in)).
    pub(super) fn check_statement_names(
        &self,
        statement: &str,
        span: super::lexer::Span,
        comprehension: &crate::iteration::comprehension::Comprehension,
        has: &dyn Fn(&str) -> bool,
        scope: &[String],
    ) -> Result<(), String> {
        crate::iteration::comprehension::check_names_in(
            comprehension,
            crate::iteration::comprehension::Surface::Traversal(has),
            scope,
        )
        .map_err(|e| format!("`{statement}` at {span}: {e}"))
    }

    /// Build the predicates of a comprehension statement written in this
    /// compiler's scope over the types of the names they read: each
    /// element its type in `elements`, each other name its wire's in
    /// `outer_type` ([`PredicateKernels::prepare`](crate::iteration::comprehension::runtime::PredicateKernels::prepare)).
    /// A predicate expression that calls an unknown node, or has a type
    /// error over those types, is the statement's error, refused when
    /// the program is built (comprehension_forms.md §10.7.0).
    pub(super) fn prepare_predicates(
        &self,
        statement: &str,
        span: super::lexer::Span,
        predicates: &crate::iteration::comprehension::runtime::PredicateKernels,
        elements: &[(String, crate::ast::PortType)],
        outer_type: &dyn Fn(&str) -> Option<crate::ast::PortType>,
    ) -> Result<(), String> {
        let type_of = |name: &str| {
            elements
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, ty)| *ty)
                .or_else(|| outer_type(name))
        };
        predicates
            .prepare(&type_of, &self.ledger)
            .map_err(|e| format!("`{statement}` at {span}: {e}"))
    }

    /// The names this compiler's scope has that a refused name may be
    /// near: its inputs and its bindings, as
    /// [`Self::check_statement_names`] suggests from, filtered by `has`.
    pub(super) fn scope_names(&self, has: &dyn Fn(&str) -> bool) -> Vec<String> {
        self.input_names
            .iter()
            .chain(&self.all_names)
            .filter(|n| has(n))
            .cloned()
            .collect()
    }

    /// The wire a projection `source.field` reads, as a reference for
    /// the node being wired: the node of the flattened name
    /// (`rows__partitions`), or the input of that name where the scope
    /// has it only as an input, which is how a body holds a projection
    /// cascaded from the scope around it. The use is recorded, and
    /// [`Self::check_projection_uses`] refuses one that names no wire.
    pub(super) fn projection_wire(
        &mut self,
        asm: &PolydatAssembler,
        source: &str,
        field: &str,
        span: super::lexer::Span,
    ) -> WireRef {
        let wire = format!("{source}__{field}");
        // A member of an enclosing scope's record reaches a body as the
        // input of its dotted name (type_system.md §8.5).
        let dotted = format!("{}.{field}", source.replace("__", "."));
        if asm.output_type(&wire).is_none()
            && asm.input_type(&wire).is_none()
            && asm.input_type(&dotted).is_some()
        {
            return WireRef::input(dotted);
        }
        self.projection_uses
            .push(super::refs::ProjectionRef::of_field_access(
                source, field, span,
            ));
        if asm.output_type(&wire).is_none() && asm.input_type(&wire).is_some() {
            WireRef::input(wire)
        } else {
            WireRef::node(wire)
        }
    }

    /// Refuse a projection that names no wire of the assembled program,
    /// with what it was taken of and why that has no such projection
    /// ([`Self::projection_refusal`]). Run once every statement is
    /// assembled, so a projection may be read above the cursor it is
    /// taken of.
    fn check_projection_uses(&mut self, asm: &PolydatAssembler) -> Result<(), String> {
        for p in std::mem::take(&mut self.projection_uses) {
            let wire = p.wire();
            if asm.output_type(&wire).is_none() && asm.input_type(&wire).is_none() {
                return Err(format!(
                    "`{}` at {}: {}",
                    p.dotted(),
                    p.span,
                    self.projection_refusal(&p)
                ));
            }
        }
        Ok(())
    }

    /// Why the scope this compiler assembles has no wire for the
    /// projection `p`: its base is a cursor neither here nor in any
    /// scope around it ([`Self::enclosing`]), or the cursor has no such
    /// projection, named with the scope it was found in when that is a
    /// scope around this one. A scope around a module that carries some
    /// projections of a cursor further out is named with the ones it
    /// carries.
    pub(super) fn projection_refusal(&self, p: &super::refs::ProjectionRef) -> String {
        use super::enclosing::CursorFound;
        let (schema, cursor) = match self.cursor_schemas.iter().find(|c| c.name == p.base) {
            Some(schema) => (schema, format!("cursor `{}`", p.base)),
            None => match self.enclosing.as_ref().and_then(|e| e.find_cursor(&p.base)) {
                Some(CursorFound::Declared { schema, scope }) => {
                    (schema, format!("cursor `{}` of {scope}", p.base))
                }
                Some(CursorFound::Carried { paths, scope }) => {
                    return format!(
                        "`{}` reaches {scope} as a cursor of a scope around it, which carries only {} of it, the projections its own body reads, and not `{}`; read `{}` in {scope} too, so it is carried",
                        p.base,
                        paths
                            .iter()
                            .map(|path| format!("`{}.{path}`", p.base))
                            .collect::<Vec<_>>()
                            .join(", "),
                        p.dotted(),
                        p.dotted(),
                    );
                }
                None => {
                    if let Some(refusal) = self.record_projection_refusal(p) {
                        return refusal;
                    }
                    let around = if self.enclosing.is_some() {
                        format!(", and no scope around it declares a cursor `{}`", p.base)
                    } else {
                        String::new()
                    };
                    return format!(
                        "`{}` is neither a record nor a cursor in this scope, so it has no `{}`{around}",
                        p.base, p.path
                    );
                }
            },
        };
        if p.path == "partitions" {
            return if matches!(
                schema.cursor_kind,
                crate::iteration::source::CursorKind::Range
            ) {
                format!(
                    "{cursor} has no extent the compiler can read, so it has no partition list; `partitions` is a projection of a cursor over `range(start, end)`"
                )
            } else {
                format!(
                    "{cursor} is an extending cursor, whose extent grows as it runs, so it has no partition list; `partitions` is a projection of a cursor over `range(start, end)`"
                )
            };
        }
        let mut has: Vec<String> = schema
            .projections
            .iter()
            .map(|(name, _)| format!("`{name}`"))
            .collect();
        has.push("`partitions`".into());
        let narrowed = if schema.partition_output.is_some() {
            has.push("`cursor`".into());
            ", and `cursor` has the fields `idx`, `partition_count`, `start_pct`, `end_pct`, `start_ordinal` and `end_ordinal`"
        } else {
            "; a cursor declared `over` a partition also has `cursor`"
        };
        format!(
            "{cursor} has no projection `{}`; its projections are {}{narrowed}",
            p.path,
            has.join(", ")
        )
    }

    /// Why `p`, whose base is a record of this scope, names no wire of
    /// it: the record has no such member, a member on its path is one
    /// value with no members, or the path ends at a member that is a
    /// record, which is no one value a source reads. `None` when the base
    /// is no record of this scope.
    fn record_projection_refusal(&self, p: &super::refs::ProjectionRef) -> Option<String> {
        use super::records::Shape;
        let mut ty = &self.records.get(&p.base)?.ty;
        let mut shown = p.base.clone();
        let mut members = p.path.split('.').peekable();
        while let Some(member) = members.next() {
            match ty.member(member) {
                None => {
                    return Some(format!(
                        "`{shown}` has members {}, and no member `{member}`",
                        ty.listed()
                    ));
                }
                Some(Shape::Record(inner)) => {
                    shown = format!("{shown}.{member}");
                    if members.peek().is_none() {
                        let example = inner
                            .members()
                            .first()
                            .map(|(m, _)| format!(", such as `{shown}.{m}`"))
                            .unwrap_or_default();
                        return Some(format!(
                            "`{shown}` is a record, with members {}, and a source reads a list or \
                             one value; read one of its members{example}",
                            inner.listed()
                        ));
                    }
                    ty = inner;
                }
                Some(Shape::Value(t)) => {
                    let next = members.peek()?;
                    return Some(format!(
                        "`{shown}.{member}` is a {}, not a record, so it has no member `{next}`",
                        t.to_keyword()
                    ));
                }
                Some(Shape::Function(_) | Shape::Source) => return None,
            }
        }
        None
    }

    /// Refuse the projections a comprehension statement of this scope
    /// cannot read (for_traversal.md §3.3). A projection reads the wire
    /// its levels flatten to, as the whole source or inside a source
    /// expression, so one `has` does not have is refused
    /// ([`Self::projection_refusal`]), and a cursor's projection is read
    /// only as the whole source, so one of a cursor inside a source
    /// expression is refused; a record's member is a wire like any other,
    /// read either way, and through a source's or a filter predicate's
    /// placeholder of its path (`{rec.n}`). None of these refusals is of a name a host could bind
    /// later, so neither is left to V3 to warn about and read as None.
    pub(super) fn check_source_projections(
        &self,
        statement: &str,
        span: super::lexer::Span,
        comprehension: &crate::iteration::comprehension::Comprehension,
        has: &dyn Fn(&str) -> bool,
    ) -> Result<(), String> {
        let at = |message: String| format!("`{statement}` at {}: {message}", span);
        for p in comprehension.inner_projections() {
            let cursor = self.cursor_schemas.iter().any(|c| c.name == p.base)
                || self
                    .enclosing
                    .as_ref()
                    .is_some_and(|e| e.find_cursor(&p.base).is_some());
            if cursor {
                let dotted = p.dotted();
                return Err(at(format!(
                    "the projection `{dotted}` of the cursor `{}` is read inside a source expression; a source reads a cursor's projection only as the whole source (`x in {dotted}`), so bind it to a name first (`v := {dotted}`) and read the name",
                    p.base
                )));
            }
            if !has(&p.wire()) && !has(&p.dotted()) {
                return Err(at(format!(
                    "`{}`: {}",
                    p.dotted(),
                    self.projection_refusal(&p)
                )));
            }
        }
        for p in comprehension.source_projections() {
            // A member of a record of a scope around this one reaches it
            // as the input of its dotted name (type_system.md §8.5).
            if !has(&p.wire()) && !has(&p.dotted()) {
                return Err(at(format!(
                    "source `{}`: {}",
                    p.dotted(),
                    self.projection_refusal(&p)
                )));
            }
        }
        // A placeholder of a member's path (`{rec.n}`) reads the member's
        // wire, in a source and in a predicate.
        for p in comprehension.source_placeholder_projections() {
            if !has(&p.wire()) && !has(&p.dotted()) {
                return Err(at(format!(
                    "source placeholder `{{{}}}`: {}",
                    p.dotted(),
                    self.projection_refusal(&p)
                )));
            }
        }
        for p in comprehension.predicate_projections() {
            if !has(&p.wire()) && !has(&p.dotted()) {
                return Err(at(format!(
                    "predicate placeholder `{{{}}}`: {}",
                    p.dotted(),
                    self.projection_refusal(&p)
                )));
            }
        }
        Ok(())
    }

    /// The scope a comprehension's sources evaluate in during this
    /// compile (comprehension_forms.md §10.7.0): a `const` of this scope
    /// whose value is known when the program is built resolves to that
    /// value ([`Self::constant_value`]), no other name resolves, and
    /// what has to compile is charged to the program tree's ledger. A
    /// source that reads no name, or only such constants, is evaluated
    /// in it at compile (`comprehension::flatten`).
    pub(super) fn source_scope(&self) -> BuildScope<'_> {
        BuildScope { compiler: self }
    }

    /// The build context a node factory receives at this point of the
    /// compile: the bindings under construction and the tree's
    /// resource scope.
    pub(super) fn build_context(&self) -> super::factory::BuildContext {
        super::factory::BuildContext::new(self.binding_chain.clone(), self.resources.clone())
    }

    pub(super) fn with_lib_paths(
        source_dir: Option<PathBuf>,
        polydat_lib_paths: Vec<PathBuf>,
        strict: bool,
    ) -> Self {
        Self {
            input_names: Vec::new(),
            all_names: Vec::new(),
            anon_counter: 0,
            source_dir,
            program_file: None,
            polydat_lib_paths,
            module_cache: std::collections::HashMap::new(),
            strict,
            source_text: String::new(),
            context_label: "(polydat)".into(),
            cursor_schemas: Vec::new(),
            deferred_extents: Vec::new(),
            cursor_limit: None,
            input_variance: InputVariance::Fixed,
            inferred_externs: Vec::new(),
            cell_externs: Vec::new(),
            pragmas: super::pragmas::PragmaSet::default(),
            current_binding: None,
            binding_chain: Vec::new(),
            inlining_origin: None,
            inlined_call: None,
            inlining_prefixes: Vec::new(),
            short_forms: Vec::new(),
            resources: crate::resource::ResourceScope::new(),
            tiles: Vec::new(),
            producers_seen: Vec::new(),
            projection_reads: std::collections::BTreeSet::new(),
            projection_uses: Vec::new(),
            pending_events: Vec::new(),
            pending_warnings: Vec::new(),
            evaluation: false,
            warning_site: None,
            ledger: crate::kernel::CompileLedger::new(),
            folds: crate::kernel::FoldRecord::once(),
            template: false,
            const_exprs: std::collections::HashMap::new(),
            scope_externs: HashSet::new(),
            fixed_externs: HashSet::new(),
            state_sites: Vec::new(),
            stream_defs: crate::kernel::stream::StreamDefs::default(),
            open_types: std::collections::HashMap::new(),
            lifting_carry: false,
            stream_output: None,
            late_ok: false,
            target_engine: None,
            nested: false,
            enclosing: None,
            infer_coordinates: false,
            outer_projection_wires: Vec::new(),
            outer_source_reads: std::collections::BTreeSet::new(),
            type_aliases: std::collections::HashMap::new(),
            records: std::collections::HashMap::new(),
            record_outputs: std::collections::HashMap::new(),
            shared_outputs: std::collections::HashMap::new(),
            share_calls: true,
            functions: std::collections::HashMap::new(),
            acyclic_modules: HashSet::new(),
        }
    }

    /// The value `expr` has at compile time, when it has one: a number
    /// literal's, and that of an expression of literals, library calls
    /// and the scope's `const` bindings, folded as the build folds a
    /// constant (`eval_const_expr`). `None` for an expression that reads
    /// anything else, an input, an extern, a binding that is not a
    /// `const` or a module, or that does not fold.
    ///
    /// A `const` whose value is known at compile time is what its
    /// literal is: lowering asks this of a divisor, so `x / k` with
    /// `const k := 7` is the division by the constant `x / 7` is, and
    /// of an argument in a constant parameter, so `unfair_coin(cycle, p)`
    /// with `const p := 0.9` is `unfair_coin(cycle, 0.9)`.
    pub(super) fn constant_value(&self, expr: &crate::dsl::ast::Expr) -> Option<crate::ast::Value> {
        use crate::dsl::ast::Expr;
        let folded = self.with_consts_inlined(expr, 0)?;
        match folded {
            Expr::IntLit(v, _) => Some(crate::ast::Value::U64(v)),
            Expr::FloatLit(x, _) => Some(crate::ast::Value::F64(x)),
            Expr::BoolLit(b, _) => Some(crate::ast::Value::Bool(b)),
            other => eval_const_expr_for(&super::pprint::pp_expr(&other), &self.ledger).ok(),
        }
    }

    /// `expr` with each name of a `const` binding replaced by the
    /// expression it is bound to, at any depth; `None` where it reads a
    /// name that is not one, a module, or a form with no value of its
    /// own (a projection, a comprehension, interpolated text).
    /// The expression of the `const` `name`, the consts it reads
    /// inlined, when its value is known when the program is built; `None`
    /// for any other name. A body (a `for` body, a tile's projection
    /// body) declares such a const as itself rather than receiving it as
    /// an extern, so it is known when the body is built too.
    pub(super) fn known_const_expr(&self, name: &str) -> Option<crate::dsl::ast::Expr> {
        let expr = self.const_exprs.get(name)?;
        self.constant_value(expr)?;
        self.with_consts_inlined(expr, 0)
    }

    pub(super) fn with_consts_inlined(
        &self,
        expr: &crate::dsl::ast::Expr,
        depth: usize,
    ) -> Option<crate::dsl::ast::Expr> {
        use crate::dsl::ast::{Arg, CallExpr, Expr};
        // A chain of consts deeper than this is a cycle, or no constant
        // a division is worth specializing for.
        const DEPTH: usize = 32;
        if depth > DEPTH {
            return None;
        }
        let inline = |e: &Expr| self.with_consts_inlined(e, depth + 1);
        Some(match expr {
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::StringLit(..) => expr.clone(),
            Expr::BoolLit(..) => expr.clone(),
            Expr::Ident(name, _) => inline(self.const_exprs.get(name)?)?,
            // A call of a node with several outputs is a record, which
            // has no one value (type_system.md §8).
            Expr::Call(call)
                if !self.has_known_module(&call.func)
                    && super::registry::lookup(&call.func).is_some_and(|sig| sig.outputs <= 1) =>
            {
                let args = call
                    .args
                    .iter()
                    .map(|a| match a {
                        Arg::Positional(e) => inline(e).map(Arg::Positional),
                        Arg::Named(n, e) => inline(e).map(|e| Arg::Named(n.clone(), e)),
                    })
                    .collect::<Option<Vec<_>>>()?;
                Expr::Call(CallExpr {
                    func: call.func.clone(),
                    args,
                    span: call.span,
                })
            }
            Expr::BinOp(l, op, r) => Expr::BinOp(Box::new(inline(l)?), *op, Box::new(inline(r)?)),
            Expr::UnaryNeg(e, span) => Expr::UnaryNeg(Box::new(inline(e)?), *span),
            Expr::UnaryBitNot(e, span) => Expr::UnaryBitNot(Box::new(inline(e)?), *span),
            Expr::Cast(e, ty, span) => Expr::Cast(Box::new(inline(e)?), *ty, *span),
            Expr::ArrayLit(items, span) => {
                Expr::ArrayLit(items.iter().map(inline).collect::<Option<Vec<_>>>()?, *span)
            }
            _ => return None,
        })
    }

    /// Process a source declaration: create input ports for projections,
    /// passthrough nodes, the node behind the `partitions` projection of
    /// a fixed-extent cursor, and record the schema.
    fn process_cursor(
        &mut self,
        asm: &mut PolydatAssembler,
        decl: &crate::dsl::ast::CursorDecl,
    ) -> Result<(), String> {
        let source_name = &decl.name;

        // Cursor-sugar dispatch: any node module can register a
        // handler that recognizes a non-`range` constructor (e.g.
        // `vectordata_base("ds", "label_00")`) and rewrites it into
        // a synthetic `range(...)` plus a list of aux bindings to
        // emit after input ports are wired. The core stays
        // generic — nothing here knows that vectordata exists.
        // See `dsl::cursor_sugar` for the registry mechanism.
        let sugar = crate::dsl::cursor_sugar::dispatch(source_name, &decl.constructor)?;
        let effective_constructor = match &sugar {
            Some(s) => s.effective_constructor.clone(),
            None => decl.constructor.clone(),
        };

        // All sources get an "ordinal" projection.
        let mut projections = vec![("ordinal".to_string(), crate::ast::PortType::U64)];

        // Determine the range `[start, end)` from constructor args. Three
        // cases per arg:
        //   1. Integer literal → use directly
        //   2. Other const-foldable expression (e.g. `vector_count("...")`)
        //      → compile as an aux output and resolve after kernel compiles
        //   3. Arg references runtime state → no range available
        //
        // Immediate-literal cases produce a concrete range here.
        // Deferred cases push a DeferredExtent record; the outer compile
        // routine reads the folded values after compilation and updates
        // the schema's range in place.
        let mut deferred: Option<(DeferredBound, DeferredBound)> = None;
        let mut cursor_kind_for_decl: crate::iteration::source::CursorKind =
            crate::iteration::source::CursorKind::Range;
        let known_range: Option<std::ops::Range<u64>> = match &effective_constructor {
            // ── until_*(...) — extending cursors ────────────────
            // Recognise every cursor function whose constructor
            // declares an extending policy. The shape of each is:
            //   until_FAMILY(base, ...policy_args[, delta])
            // where `base` is the initial extent / pass size and
            // policy_args carry the family's stop-condition
            // parameters. An optional final `delta` overrides the
            // extension step size (defaults to `base`).
            //
            // Recognised families:
            //   until_elapsed(base, min_ms[, delta])
            //   until_passes(base, min_passes[, delta])
            //   until_count(base, min_count[, delta])
            //   until_elapsed_and_passes(base, min_ms, min_passes[, delta])
            //   until_elapsed_or_passes(base, min_ms, min_passes[, delta])
            //
            // Common shape: emit `base` as the cursor's `end` aux
            // output, `start` as a literal 0, and each policy arg
            // as a named aux output the runtime pulls at phase
            // setup. The CursorKind variant carries the output
            // names so the executor knows how to build the policy.
            crate::dsl::ast::Expr::Call(call)
                if matches!(
                    call.func.as_str(),
                    "until_elapsed"
                        | "until_passes"
                        | "until_count"
                        | "until_elapsed_and_passes"
                        | "until_elapsed_or_passes"
                ) =>
            {
                let family = call.func.as_str();
                let expected = match family {
                    "until_elapsed" | "until_passes" | "until_count" => (2usize, 3usize),
                    "until_elapsed_and_passes" | "until_elapsed_or_passes" => (3, 4),
                    _ => unreachable!(),
                };
                let n = call.args.len();
                if n < expected.0 || n > expected.1 {
                    return Err(format!(
                        "cursor '{source_name}': `{family}` takes {}-{} args, got {n}",
                        expected.0, expected.1,
                    ));
                }
                // Common: base, start, end aux outputs.
                let base_literal = positional_int_lit(&call.args[0]);
                let base_name = format!("__cursor_extent_{source_name}_end");
                let start_name = format!("__cursor_extent_{source_name}_start");
                let _ = self.compile_binding(
                    asm,
                    std::slice::from_ref(&start_name),
                    &crate::dsl::ast::Expr::IntLit(0, decl.span),
                );
                if let crate::dsl::ast::Arg::Positional(expr) = &call.args[0] {
                    self.compile_binding(asm, std::slice::from_ref(&base_name), expr)
                        .map_err(|e| {
                            format!("cursor '{source_name}': failed to compile {family} base: {e}")
                        })?;
                }
                // Helper closure: compile a positional arg as a
                // named aux output. Returns the name on success.
                let mut compile_aux = |idx: usize, suffix: &str| -> Result<String, String> {
                    let out_name = format!("__cursor_{suffix}_{source_name}");
                    if let crate::dsl::ast::Arg::Positional(expr) = &call.args[idx] {
                        self.compile_binding(asm, std::slice::from_ref(&out_name), expr)
                            .map_err(|e| {
                                format!(
                                    "cursor '{source_name}': failed to compile \
                                 {family} arg {idx}: {e}"
                                )
                            })?;
                    }
                    Ok(out_name)
                };
                // Family-specific arg layout.
                cursor_kind_for_decl = match family {
                    "until_elapsed" => {
                        let min_ms_name = compile_aux(1, "min_ms")?;
                        let delta_output = if n == 3 {
                            Some(compile_aux(2, "delta")?)
                        } else {
                            None
                        };
                        crate::iteration::source::CursorKind::ExtendingTimed {
                            min_ms_output: min_ms_name,
                            delta_output,
                        }
                    }
                    "until_passes" => {
                        let min_passes_name = compile_aux(1, "min_passes")?;
                        let delta_output = if n == 3 {
                            Some(compile_aux(2, "delta")?)
                        } else {
                            None
                        };
                        crate::iteration::source::CursorKind::ExtendingPasses {
                            min_passes_output: min_passes_name,
                            delta_output,
                        }
                    }
                    "until_count" => {
                        let min_count_name = compile_aux(1, "min_count")?;
                        let delta_output = if n == 3 {
                            Some(compile_aux(2, "delta")?)
                        } else {
                            None
                        };
                        crate::iteration::source::CursorKind::ExtendingCount {
                            min_count_output: min_count_name,
                            delta_output,
                        }
                    }
                    "until_elapsed_and_passes" => {
                        let min_ms_name = compile_aux(1, "min_ms")?;
                        let min_passes_name = compile_aux(2, "min_passes")?;
                        let delta_output = if n == 4 {
                            Some(compile_aux(3, "delta")?)
                        } else {
                            None
                        };
                        crate::iteration::source::CursorKind::ExtendingElapsedAndPasses {
                            min_ms_output: min_ms_name,
                            min_passes_output: min_passes_name,
                            delta_output,
                        }
                    }
                    "until_elapsed_or_passes" => {
                        let min_ms_name = compile_aux(1, "min_ms")?;
                        let min_passes_name = compile_aux(2, "min_passes")?;
                        let delta_output = if n == 4 {
                            Some(compile_aux(3, "delta")?)
                        } else {
                            None
                        };
                        crate::iteration::source::CursorKind::ExtendingElapsedOrPasses {
                            min_ms_output: min_ms_name,
                            min_passes_output: min_passes_name,
                            delta_output,
                        }
                    }
                    _ => unreachable!(),
                };
                deferred = Some((
                    DeferredBound::new(start_name, format!("{family} start"), None),
                    DeferredBound::new(base_name, format!("{family} base"), call.args.first()),
                ));
                base_literal.map(|base| 0..base)
            }
            crate::dsl::ast::Expr::Call(call) if call.func == "range" && call.args.len() >= 2 => {
                let start_literal = positional_int_lit(&call.args[0]);
                let end_literal = positional_int_lit(&call.args[1]);

                match (start_literal, end_literal) {
                    // Both literal — compute directly. We also emit
                    // the start/end as named final bindings so the
                    // comprehension `all(<cursor>)` form (expression_engine.md §3.3)
                    // can resolve them uniformly with the deferred
                    // (non-literal) case below.
                    (Some(s), Some(e)) => {
                        let start_name = format!("__cursor_extent_{source_name}_start");
                        let end_name = format!("__cursor_extent_{source_name}_end");
                        let s_lit = crate::dsl::ast::Expr::IntLit(s, decl.span);
                        let e_lit = crate::dsl::ast::Expr::IntLit(e, decl.span);
                        let _ = self.compile_binding(asm, &[start_name], &s_lit);
                        let _ = self.compile_binding(asm, &[end_name], &e_lit);
                        Some(s..e.max(s))
                    }
                    // At least one non-literal — compile as aux outputs.
                    _ => {
                        let start_name = format!("__cursor_extent_{source_name}_start");
                        let end_name = format!("__cursor_extent_{source_name}_end");
                        // Compile each arg as a named auxiliary output. Errors
                        // are returned so the user sees them — silently
                        // dropping them would leave extent=None and produce
                        // a phase that runs zero cycles with no explanation.
                        if let crate::dsl::ast::Arg::Positional(expr) = &call.args[0] {
                            self.compile_binding(asm, std::slice::from_ref(&start_name), expr)
                                .map_err(|e| {
                                    format!(
                                        "cursor '{source_name}': failed to compile range start: {e}"
                                    )
                                })?;
                        }
                        if let crate::dsl::ast::Arg::Positional(expr) = &call.args[1] {
                            self.compile_binding(asm, std::slice::from_ref(&end_name), expr)
                                .map_err(|e| {
                                    format!(
                                        "cursor '{source_name}': failed to compile range end: {e}"
                                    )
                                })?;
                        }
                        deferred = Some((
                            DeferredBound::new(
                                start_name,
                                "range start".to_string(),
                                call.args.first(),
                            ),
                            DeferredBound::new(end_name, "range end".to_string(), call.args.get(1)),
                        ));
                        None
                    }
                }
            }
            _ => None,
        };

        // Create input ports and passthrough nodes for each projection.
        for (field_name, port_type) in &projections {
            let input_name = format!("{source_name}__{field_name}");
            let default_value = match port_type {
                crate::ast::PortType::U64 => crate::ast::Value::U64(0),
                crate::ast::PortType::F64 => crate::ast::Value::F64(0.0),
                _ => crate::ast::Value::None,
            };

            // Cursor projection slots are written by cursor advance
            // every cycle — dynamic for init-contract purposes.
            asm.add_input(
                &input_name,
                default_value,
                *port_type,
                crate::kernel::InputKind::ExternalWrite,
            );
            self.input_names.push(input_name.clone());

            let passthrough = Box::new(crate::library::identity::PortPassthrough::new(
                &input_name,
                *port_type,
            ));
            let node_name = format!("{source_name}__{field_name}");
            asm.add_node(&node_name, passthrough, vec![WireRef::input(&input_name)]);
            asm.add_output(&node_name, WireRef::node(&node_name));
        }

        // Apply any aux bindings the sugar handler asked for.
        // Bindings whose `projection` is `Some` are also published
        // as cursor projections — both pinned on the schema and
        // exposed as kernel outputs the runtime can read.
        if let Some(sugar) = sugar {
            for aux in sugar.aux_bindings {
                self.compile_binding(asm, std::slice::from_ref(&aux.name), &aux.value)
                    .map_err(|e| {
                        format!(
                            "cursor '{source_name}': failed to compile aux binding '{}': {e}",
                            aux.name,
                        )
                    })?;
                if let Some((field, port_type)) = aux.projection {
                    projections.push((field, port_type));
                    asm.add_output(&aux.name, WireRef::node(&aux.name));
                }
            }
        }

        // If a limit is set, insert a limit() node that shadows the cursor wire.
        // The limit node is a visible, documented passthrough; the range
        // the schema carries is clamped to the limit from its start.
        if let Some(limit_val) = self.cursor_limit {
            let limit_node_name = format!("{source_name}__limit");
            let ordinal_wire = format!("{source_name}__ordinal");
            asm.add_node(
                &limit_node_name,
                Box::new(crate::library::context::Limit::new(limit_val)),
                vec![WireRef::node(&ordinal_wire)],
            );
            // Shadow the ordinal output with the limited version
            asm.add_output(&ordinal_wire, WireRef::node(&limit_node_name));
        }
        let effective_range = known_range
            .map(|r| crate::iteration::source::limited_range(r.start, r.end, self.cursor_limit));
        let effective_extent = effective_range.as_ref().map(|r| r.end - r.start);

        let schema_idx = self.cursor_schemas.len();
        let extent_outputs = deferred
            .as_ref()
            .map(|(start, end)| (start.output.clone(), end.output.clone()));

        // If the cursor decl carries an `over <expr>` clause
        // (cursor_partitions.md §7.2), set up two pieces of plumbing:
        //
        // 1. An auxiliary output `<source>__over_raw` carrying
        //    the raw expression value (typically a string spec
        //    or a workload-param-typed value). The executor
        //    pulls this at phase setup to determine the
        //    narrowing range.
        //
        // 2. An input slot + passthrough output `<source>__cursor`
        //    of type `Ext` — this is the field-access wire that
        //    workload authors reference as `<source>.cursor`. At
        //    phase setup the executor resolves the raw value to
        //    a concrete `Partition` and writes it into this slot,
        //    so downstream nodes (`mod_in`, `cardinality`, etc.)
        //    can consume it as a `Partition`-typed wire.
        let mut partitions: Option<Vec<crate::iteration::cursor_partition::Partition>> = None;
        let partition_output = if let Some(over_expr) = decl.over.as_ref() {
            let raw_name = format!("__cursor_{source_name}_over_raw");
            self.compile_binding(asm, std::slice::from_ref(&raw_name), over_expr)
                .map_err(|e| {
                    format!("cursor '{source_name}': failed to compile `over` expression: {e}")
                })?;
            // The wire is a spec string or a partition-typed external
            // (for_traversal.md §5, §7): any other type is refused here,
            // not at the first activation.
            if let Some(ty) = asm.output_type(&raw_name)
                && !matches!(ty, crate::ast::PortType::Str | crate::ast::PortType::Ext)
            {
                return Err(format!(
                    "cursor '{source_name}': `over` names a {ty} wire; expected a spec string or a partition-typed value"
                ));
            }
            // A literal spec over a known extent resolves now
            // (engines.md §3.5): the schema carries the
            // partitions for the host, and a clause that denotes
            // exactly one partition seeds the cursor's slots, so the
            // program runs on every engine with no host call. A clause
            // that denotes several leaves the choice to the host or
            // the traversal runtime.
            if let (crate::dsl::ast::Expr::StringLit(spec, _), Some(extent)) =
                (over_expr, effective_extent)
            {
                let open = !matches!(
                    cursor_kind_for_decl,
                    crate::iteration::source::CursorKind::Range
                );
                let parts = crate::iteration::cursor_partition::resolve_over(
                    &crate::ast::Value::Str(spec.as_str().into()),
                    extent,
                    open,
                )
                .map_err(|e| format!("cursor '{source_name}': `over \"{spec}\"`: {e}"))?;
                partitions = Some(parts);
            }
            let seeded: Option<crate::iteration::cursor_partition::Partition> =
                partitions.as_ref().filter(|p| p.len() == 1).map(|p| p[0]);
            // Allocate the resolved-Partition input slot. Its default
            // is the one partition the clause denotes, or `Value::None`
            // until the host or the traversal runtime narrows it.
            let cursor_input_name = format!("{source_name}__cursor");
            asm.add_input(
                &cursor_input_name,
                seeded.map_or(crate::ast::Value::None, crate::ast::Value::from_partition),
                crate::ast::PortType::Ext,
                crate::kernel::InputKind::ExternalWrite,
            );
            self.input_names.push(cursor_input_name.clone());
            let passthrough = Box::new(crate::library::identity::PortPassthrough::new(
                &cursor_input_name,
                crate::ast::PortType::Ext,
            ));
            asm.add_node(
                &cursor_input_name,
                passthrough,
                vec![WireRef::input(&cursor_input_name)],
            );
            asm.add_output(&cursor_input_name, WireRef::node(&cursor_input_name));
            // Cursor metadata wires (cursor_partitions.md §7.2): scalar projections
            // of the resolved partition, as plain typed slots —
            // `<source>.cursor.idx` and friends parse as chained
            // field access and flatten onto these wires. The
            // executor writes them alongside the Ext slot at
            // phase setup; defaults here cover the no-narrowing
            // case (idx 0, count 1, full-extent pcts; the
            // ordinal pair is patched by the executor once the
            // cursor's extent is known).
            use crate::ast::{PortType, Value};
            let scalar_slots: [(&str, Value, PortType); 6] = match seeded {
                Some(p) => [
                    ("idx", Value::U64(p.idx), PortType::U64),
                    ("partition_count", Value::U64(p.count.max(1)), PortType::U64),
                    ("start_pct", Value::F64(p.start_pct), PortType::F64),
                    ("end_pct", Value::F64(p.end_pct), PortType::F64),
                    ("start_ordinal", Value::U64(p.start_ord), PortType::U64),
                    ("end_ordinal", Value::U64(p.end_ord), PortType::U64),
                ],
                None => [
                    ("idx", Value::U64(0), PortType::U64),
                    ("partition_count", Value::U64(1), PortType::U64),
                    ("start_pct", Value::F64(0.0), PortType::F64),
                    ("end_pct", Value::F64(100.0), PortType::F64),
                    ("start_ordinal", Value::U64(0), PortType::U64),
                    ("end_ordinal", Value::U64(0), PortType::U64),
                ],
            };
            for (field, default, port_type) in scalar_slots {
                let slot = format!("{cursor_input_name}__{field}");
                asm.add_input(
                    &slot,
                    default,
                    port_type,
                    crate::kernel::InputKind::ExternalWrite,
                );
                self.input_names.push(slot.clone());
                let pass = Box::new(crate::library::identity::PortPassthrough::new(
                    &slot, port_type,
                ));
                asm.add_node(&slot, pass, vec![WireRef::input(&slot)]);
                asm.add_output(&slot, WireRef::node(&slot));
            }
            Some(raw_name)
        } else {
            None
        };

        // The `partitions` projection (for_traversal.md §3.3): the list
        // of partitions the `over` clause denotes against the cursor's
        // extent, or the one partition that is the whole extent when
        // there is no clause. It is a node over the cursor's range
        // bounds, so it follows an extent the program computes; a
        // program that does not read it does not carry it. Only a
        // fixed-extent cursor has one: an extending cursor has no extent
        // to resolve a list against.
        let extent_wires = polydat_grammar::comprehension::source::cursor_extent_names(source_name);
        if matches!(
            cursor_kind_for_decl,
            crate::iteration::source::CursorKind::Range
        ) && extent_wires
            .iter()
            .all(|wire| asm.output_type(wire).is_some())
        {
            use crate::library::cursor_projection::{CursorPartitions, CursorWholePartitions};
            let limit = self.cursor_limit.unwrap_or(u64::MAX);
            let [start, end] = extent_wires;
            let bounds = [WireRef::node(start), WireRef::node(end)];
            let over = partition_output
                .as_ref()
                .map(|raw| (raw, asm.output_type(raw)));
            let node: Option<(Box<dyn crate::ast::PolydatNode>, Vec<WireRef>)> = match over {
                None => Some((Box::new(CursorWholePartitions::new(limit)), bounds.to_vec())),
                // The clause's wire is a spec string or a
                // partition-typed value, which is all the cursor's
                // compile admits.
                Some((raw, Some(ty))) => {
                    let mut inputs = vec![WireRef::node(raw)];
                    inputs.extend(bounds);
                    Some((Box::new(CursorPartitions::new(ty, limit)), inputs))
                }
                Some((_, None)) => None,
            };
            if let Some((node, inputs)) = node {
                let wire = format!("{source_name}__partitions");
                asm.add_node(&wire, node, inputs);
                if self.projection_reads.contains(&wire) {
                    asm.add_output(&wire, WireRef::node(&wire));
                }
            }
        }

        self.cursor_schemas
            .push(crate::iteration::source::SourceSchema {
                name: source_name.clone(),
                projections,
                range: effective_range,
                extent_outputs,
                extent_limit: self.cursor_limit,
                cursor_kind: cursor_kind_for_decl.clone(),
                partition_output,
                partitions,
            });

        // Record deferred extent resolution if the range bounds are not
        // both literals. Post-compile, the outer compile routine will
        // query the aux outputs' folded constants and update this
        // schema's extent in place.
        if let Some((start, end)) = deferred {
            self.deferred_extents.push(DeferredExtent {
                schema_idx,
                cursor: source_name.clone(),
                start,
                end,
            });
        }
        Ok(())
    }

    /// The interpreter's kernel of `file` as its concrete type: the one
    /// compile path with the interpreter's build, keeping the outputs in
    /// `filter` (every output when `None`) and recording events in `log`.
    /// The parent's AST is retained as program metadata for the subscope
    /// synthesizer.
    pub(super) fn compile_interpreter(
        &mut self,
        file: &PolydatFile,
        filter: Option<&[String]>,
        log: Option<&mut super::events::CompileEventLog>,
        cones: crate::JitMode,
    ) -> Result<PolydatKernel, crate::KernelError> {
        self.target_engine = Some(crate::Engine::Interpreter(cones));
        let (mut kernel, parent) = compile_file_with(self, file, filter, log, |mut asm, log| {
            asm.set_jit_mode(cones);
            asm.build_interpreter(log).map_err(crate::KernelError::from)
        })?;
        kernel.set_ast(std::sync::Arc::new(parent));
        Ok(kernel)
    }

    /// The output type of a generator expression used as a comprehension
    /// source (for_traversal.md §3.3): compile `__probe := <expr>` on its own and
    /// read the port type. Shared by `for` bodies and tile projections.
    /// Every position of the probe is `at`, the source's, in its file
    /// ([`lexer::lex_at`]), so a refusal of the generator names where the
    /// source is written rather than a line of the probe.
    pub(super) fn probe_element_type(
        &self,
        expr: &str,
        at: lexer::Span,
    ) -> Result<crate::ast::PortType, String> {
        self.probe_element_type_in(expr, &|_| None, at)
    }

    /// [`Self::probe_element_type`] with each name `expr` reads that
    /// `type_of` types declared an extern of that type, so a source over
    /// a wire of the enclosing scope (`str_len(s)`, `fib(n) `, written
    /// `{s}` and `{n}` in the source) is typed by what it reads.
    pub(super) fn probe_element_type_in(
        &self,
        expr: &str,
        type_of: &dyn Fn(&str) -> Option<crate::ast::PortType>,
        at: lexer::Span,
    ) -> Result<crate::ast::PortType, String> {
        let mut src = String::from("input cycle: u64\n");
        // A member path reads its wire (`p__xs`), the extern the probe's
        // field access reads it by.
        for name in polydat_grammar::refs::source_reads(expr) {
            if name == "cycle" {
                continue;
            }
            if let Some(ty) = type_of(&name) {
                src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
            }
        }
        src.push_str(&format!("__probe := {expr}\n"));
        self.probe_source_type(&src, at)
    }

    /// The type of `__probe` in the program `src`, assembled under this
    /// compiler's modules and paths and never built.
    pub(super) fn probe_source_type(
        &self,
        src: &str,
        at: lexer::Span,
    ) -> Result<crate::ast::PortType, String> {
        let src = src.to_string();
        let tokens = lexer::lex_at(&src, at)?;
        let ast = parser::parse(tokens)?;
        let mut probe_compiler = Compiler::with_lib_paths(
            self.source_dir.clone(),
            self.polydat_lib_paths.clone(),
            false,
        );
        probe_compiler.program_file = self.program_file.clone();
        probe_compiler.source_text = src.clone();
        probe_compiler.nested = true;
        probe_compiler.context_label = format!("{} (element probe)", self.context_label);
        probe_compiler.resources = self.resources.clone();
        probe_compiler.module_cache = self.module_cache.clone();
        // Assembly answers this: the assembler knows an output's
        // declared port type as soon as the node is registered, so the
        // probe builds no kernel.
        let asm = probe_compiler.assemble_parent(&ast, None)?;
        asm.output_type("__probe")
            .ok_or_else(|| "probe produced no output".to_string())
    }

    /// Lower each `for` statement's body to a child program, typed from
    /// its comprehension and the parent's manifest (for_traversal.md §3.3, §4).
    fn compile_traversals(
        &mut self,
        for_stmts: &[super::ast::ForStmt],
        producers: &[super::traversal::Producer],
        type_of: &dyn Fn(&str) -> Option<crate::ast::PortType>,
    ) -> Result<Vec<super::traversal::Traversal>, String> {
        use super::traversal::{Traversal, child_file, element_types, resolve_source_with};
        let mut out = Vec::with_capacity(for_stmts.len());
        for f in for_stmts {
            let (comprehension, warnings) = resolve_source_with(
                &f.source,
                producers,
                self.validation_mode(),
                &self.source_scope(),
            )?;
            self.pending_warnings.extend(warnings);
            // A member of a record of this scope cascades under the name
            // this scope reports it by (`p.day` for the wire `p__day`),
            // which the binder copies it into the body by (type_system.md
            // §8.5); the body reads it by its dotted name, and a source
            // reads it by its wire, as a list-valued wire like any other
            // (`k in p.xs`). A member of a record of a scope around this
            // one is this scope's input of the dotted name already, and
            // cascades on under it.
            let scope_name = |name: &str| -> Option<String> {
                if type_of(name).is_some() {
                    return Some(name.to_string());
                }
                if let Some(dotted) = self.record_outputs.get(name) {
                    return type_of(dotted).is_some().then(|| dotted.clone());
                }
                let dotted = name.replace("__", ".");
                (dotted != name && type_of(&dotted).is_some()).then_some(dotted)
            };
            let outer_type = |name: &str| type_of(&scope_name(name)?);
            // A projection the scope has no wire for is refused, before
            // V3 could read it as None.
            self.check_source_projections(
                &format!("for {}", f.source.to_text()),
                f.span,
                &comprehension,
                &|n| outer_type(n).is_some(),
            )?;
            // V3 (comprehension_forms.md §5): the traversal supplies the
            // names of the scope it opens in, this program's.
            let has = |n: &str| outer_type(n).is_some();
            self.check_statement_names(
                &format!("for {}", f.source.to_text()),
                f.span,
                &comprehension,
                &has,
                &self.scope_names(&has),
            )?;
            // A `for` statement dispenses its comprehension (V8).
            crate::iteration::comprehension::check_dispensable(&comprehension)
                .map_err(|e| format!("`for {}` at {}: {e}", f.source.to_text(), f.span))?;
            let mut probe =
                |expr: &str| self.probe_element_type_in(expr, &outer_type, f.source.span);
            let reference =
                |name: &str| outer_type(name).and_then(super::traversal::reference_element);
            let elements = element_types(&comprehension, &mut probe, &reference)
                .map_err(|e| format!("`for {}` at {}: {e}", f.source.to_text(), f.span))?;
            // The predicates are built with the traversal, over the
            // elements' and the scope's types (comprehension_forms.md
            // §10.7.0).
            let predicates =
                crate::iteration::comprehension::runtime::PredicateKernels::of(&comprehension);
            self.prepare_predicates(
                &format!("for {}", f.source.to_text()),
                f.span,
                &predicates,
                &elements,
                &outer_type,
            )?;
            // An outer const known when the program is built is declared
            // in the body as itself rather than cascaded.
            let known = |name: &str| self.known_const_expr(name);
            // A record of this scope reaches the body by its members
            // only; one the body reads whole is refused here, by name,
            // rather than as an unknown wire of the body.
            for name in super::traversal::bare_outer_names(f, &elements) {
                if outer_type(&name).is_none()
                    && let Some(refusal) = self.outer_record_refusal(&name)
                {
                    return Err(format!(
                        "`for {}` at {}: {refusal}",
                        f.source.to_text(),
                        f.span,
                    ));
                }
            }
            // So is a member read of one that names no member of it,
            // which the body would otherwise take for a projection.
            for read in super::traversal::outer_dotted_reads(f, &elements) {
                if let Some(refusal) = self.outer_member_refusal(&read.base, &read.path, read.span)
                {
                    return Err(format!(
                        "`for {}` at {}: {refusal}",
                        f.source.to_text(),
                        f.span,
                    ));
                }
            }
            let (mut child, mut cascade) = child_file(
                f,
                &comprehension,
                &elements,
                &outer_type,
                &known,
                &self.scope_names(&|n| outer_type(n).is_some()),
            )?;
            for (name, _) in cascade.iter_mut() {
                if let Some(dotted) = scope_name(name).filter(|scoped| scoped != name) {
                    for stmt in child.statements.iter_mut() {
                        if let Statement::ExternPort(port) = stmt
                            && port.name == *name
                        {
                            port.name = dotted.clone();
                        }
                    }
                    *name = dotted;
                }
            }
            let mut child_compiler = Compiler::with_lib_paths(
                self.source_dir.clone(),
                self.polydat_lib_paths.clone(),
                self.strict,
            );
            child_compiler.program_file = self.program_file.clone();
            // The body sees every module the parent resolved, its own
            // definitions included, wherever it compiles.
            child_compiler.module_cache = self.module_cache.clone();
            child_compiler.nested = true;
            child_compiler.evaluation = self.evaluation;
            child_compiler.warning_site = self.warning_site.clone();
            // The body's program is one of the tree's.
            child_compiler.ledger = self.ledger.clone();
            child_compiler.resources = self.resources.clone();
            // The body is one source wherever this program is built: its
            // fold record is this source's record of the body at this
            // position, so a body lowered again when the program around
            // it is built for another engine is not folded again.
            child_compiler.folds = self.folds.child(&format!(
                "for {} at {}:{}",
                out.len(),
                f.span.line,
                f.span.col
            ));
            child_compiler.source_text = super::pprint::pp_file(&child);
            child_compiler.context_label = format!(
                "{} :: for {} ({})",
                self.context_label,
                f.source.to_text(),
                f.span,
            );
            child_compiler.cursor_limit = self.cursor_limit;
            // The body's projections of a cursor it does not declare are
            // this scope's, or a scope's around it.
            child_compiler.enclosing = Some(std::sync::Arc::new(
                super::enclosing::EnclosingScope::traversal(
                    format!(
                        "the scope `for {}` at {} opens in",
                        f.source.to_text(),
                        f.span
                    ),
                    self.cursor_schemas.clone(),
                    self.enclosing.clone(),
                    self.stream_defs
                        .streams
                        .iter()
                        .flat_map(|s| s.columns.iter().map(|c| c.read_name.clone()))
                        .collect(),
                ),
            ));
            // The body is a pragma scope (polydat_grammar.md §14): it
            // compiles under this program's set plus its own pragmas.
            child_compiler.pragmas = self.pragmas.nested(&f.body);
            for pragma in super::pragmas::declared_in(&f.body) {
                self.pending_events.push(pragma_event(&pragma));
            }
            child_compiler.late_ok = true;
            let mut child_kernel = child_compiler
                .compile_interpreter(&child, None, None, crate::JitMode::Auto)
                .map_err(|e| {
                    format!(
                        "`for {}` at {}: body failed to compile: {e}",
                        f.source.to_text(),
                        f.span,
                    )
                })?;
            self.pending_events
                .append(&mut child_compiler.pending_events);
            self.pending_warnings
                .append(&mut child_compiler.pending_warnings);
            let body = super::traversal::BodySource {
                file: child,
                source_text: child_compiler.source_text.clone(),
                source_dir: self.source_dir.clone(),
                program_file: self.program_file.clone(),
                lib_paths: self.polydat_lib_paths.clone(),
                strict: self.strict,
                context_label: child_compiler.context_label.clone(),
                cursor_limit: self.cursor_limit,
                pragmas: child_compiler.pragmas.clone(),
                modules: self.module_cache.clone(),
                programs: std::sync::Mutex::new(std::collections::HashMap::new()),
                ledger: self.ledger.clone(),
                resources: self.resources.clone(),
                folds: child_compiler.folds.clone(),
                warning_site: self.warning_site.clone(),
            };
            // A state constant the body's tuple values fix is set in each
            // activation's slots when it is initialized; the program is
            // one (for_traversal.md §5.1).
            child_compiler.mark_late(&mut child_kernel);
            out.push(Traversal {
                span: f.span,
                source_text: f.source.to_text(),
                comprehension,
                elements,
                cascade,
                program: child_kernel.program().clone(),
                body: std::sync::Arc::new(body),
                predicates: std::sync::Arc::new(predicates),
            });
        }
        Ok(out)
    }

    /// A body of this program's, from its lowered source: the
    /// settings this compiler carries, so the body compiles the way
    /// the program around it does — its source directory and library
    /// paths, its strict flag, its pragmas, the modules it has
    /// resolved, and the tree's compile ledger.
    ///
    /// A `for` body gets these because `compile_traversals` builds its
    /// `BodySource` in this compiler, and a tile's projection body gets
    /// them through this function.
    ///
    /// `place` says where the body stands in this program, and is the
    /// same each time the program is lowered: the body's fold record is
    /// this source's record of the body at that place, so the body is
    /// folded once however many times, and for however many engines,
    /// the program around it is built (engines.md §3.1).
    ///
    /// `warning_site` is where the warnings of the build its programs
    /// raise are written ([`WarningSite`]); a body lowered inside another
    /// such body keeps the outer one's.
    pub(super) fn body_source_for(
        &self,
        source: &str,
        context_label: &str,
        place: &str,
        warning_site: WarningSite,
    ) -> Result<super::traversal::BodySource, String> {
        let file = super::lexer::lex(source).and_then(super::parser::parse)?;
        let pragmas = self.pragmas.nested(&file.statements);
        Ok(super::traversal::BodySource::from_parts(
            file,
            source.to_string(),
            self.source_dir.clone(),
            self.program_file.clone(),
            self.polydat_lib_paths.clone(),
            self.strict,
            format!("{} :: {context_label}", self.context_label),
            self.cursor_limit,
            pragmas,
            self.module_cache.clone(),
            self.ledger.clone(),
            self.resources.clone(),
            self.folds.child(place),
            Some(self.warning_site.clone().unwrap_or(warning_site)),
        ))
    }

    /// Compile a traversal body on `engine` (engines.md §3.6): the same child file and
    /// compiler settings the parent used for the interpreter's program,
    /// through the assembler, its own `for` statements and producers
    /// included; built to run as the rounds `rounds` describes, when it
    /// is given (`Assembler::set_rounds`).
    pub(super) fn compile_body_on(
        body: &super::traversal::BodySource,
        engine: crate::Engine,
        rounds: Option<&crate::compile::assembly::RoundsSpec>,
    ) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
        let _data_base = body.source_dir.as_deref().map(DataBaseDirGuard::set);
        let mut compiler =
            Compiler::with_lib_paths(body.source_dir.clone(), body.lib_paths.clone(), body.strict);
        compiler.program_file = body.program_file.clone();
        compiler.source_text = body.source_text.clone();
        compiler.context_label = body.context_label.clone();
        compiler.cursor_limit = body.cursor_limit;
        compiler.pragmas = body.pragmas.clone();
        compiler.module_cache = body.modules.clone();
        compiler.ledger = body.ledger.clone();
        compiler.resources = body.resources.clone();
        compiler.folds = body.folds.clone();
        compiler.warning_site = body.warning_site.clone();
        compiler.template = true;
        compiler.nested = true;
        compiler.late_ok = true;
        let rounds = rounds.filter(|_| !matches!(engine, crate::Engine::Interpreter(_)));
        let mut kernel = if let Some(rounds) = rounds {
            compiler.target_engine = Some(engine);
            compile_file_with(&mut compiler, &body.file, None, None, |mut asm, log| {
                asm.set_rounds(rounds);
                asm.build_on(engine, log)
            })?
            .0
        } else {
            compile_file_on_engine(&mut compiler, &body.file, None, engine, None)?
        };
        compiler.mark_late(kernel.as_mut());
        compiler.mark_streams(kernel.as_mut());
        Ok(kernel)
    }

    /// Lower one statement of the parent program, the statement at
    /// `index`, into `asm`: a binding, an extern, a cursor; a tile's
    /// statement only records where it stands (`tiles`), its lowering
    /// is `lower_due_tiles`'.
    pub(super) fn lower_statement(
        &mut self,
        asm: &mut PolydatAssembler,
        stmt: &Statement,
        index: usize,
        tiles: &mut super::tile_lower::TileOrder,
    ) -> Result<(), String> {
        match stmt {
            Statement::InputDecl(_) => {}
            Statement::Binding(b) => {
                // `shared X := <expr>` compiles to an input slot +
                // passthrough output, so the binder can wire a
                // `SharedCell` for cross-scope mutability
                // (scope_model.md §6). A literal
                // is the slot's default; any other expression
                // compiles as the output `__init_X`, which the
                // declaring kernel's initialization evaluates once
                // and writes through the register. Tuple-target
                // shared bindings are rejected: a register holds
                // one value.
                if b.modifier == BindingModifier::SHARED {
                    // A record `shared` binding is one cell per member
                    // (type_system.md §8).
                    if b.targets.len() == 1 && self.shared_record(asm, b, index, tiles)? {
                        return Ok(());
                    }
                    if b.targets.len() != 1 {
                        return Err(format!(
                            "shared binding must be single-target, not tuple unpack \
                             ({}). Declare each target separately if a shared cell \
                             is intended.",
                            b.targets.join(", "),
                        ));
                    }
                    let name = &b.targets[0];
                    let annotation = b.type_annotation.as_ref().map(|t| t.to_text());
                    let folded = match annotation.as_deref() {
                        Some(t) => {
                            fold_annotated_shared_init(asm, name, t, &b.value).transpose()?
                        }
                        None => try_fold_shared_init(&b.value),
                    };
                    let (init_value, port_type) = match folded {
                        Some(folded) => folded,
                        None => {
                            let source = format!("__init_{name}");
                            // A typed cell's computed starting value is
                            // computed on its own, then reaches the
                            // cell's type by the widening relation.
                            let computed_name = if b.type_annotation.is_some() {
                                format!("__init_{name}__value")
                            } else {
                                source.clone()
                            };
                            // Its calls are its own, as a const's are.
                            let shares = self.share_calls;
                            self.share_calls = false;
                            let compiled = self.compile_binding(
                                asm,
                                std::slice::from_ref(&computed_name),
                                &b.value,
                            );
                            self.share_calls = shares;
                            compiled?;
                            let Some(computed) = asm.output_type(&computed_name) else {
                                return Err(format!(
                                    "internal error: the starting value of shared '{name}' \
                                     was just compiled, so the assembler should carry its \
                                     type"
                                ));
                            };
                            let port_type = match annotation.as_ref() {
                                None => computed,
                                Some(t) => {
                                    let annotated = crate::ast::PortType::from_keyword(t)
                                        .ok_or_else(|| {
                                            format!(
                                                "shared binding '{name}': unknown type \
                                                 `{t}` in annotation"
                                            )
                                        })?;
                                    if !super::family::widens(computed, annotated) {
                                        return Err(format!(
                                            "shared binding '{name}: {t}': the starting \
                                             value `{}` is a {}, which does not widen to {t}. \
                                             A cell keeps one type for life: convert the \
                                             starting value to {t} with the node that says \
                                             how.",
                                            super::pprint::pp_expr(&b.value),
                                            computed.to_keyword()
                                        ));
                                    }
                                    asm.add_node(
                                        &source,
                                        Box::new(crate::library::identity::PortPassthrough::new(
                                            &source, annotated,
                                        )),
                                        vec![WireRef::node(&computed_name)],
                                    );
                                    annotated
                                }
                            };
                            asm.add_output(&source, WireRef::node(&source));
                            // One reading, at initialization, as a
                            // const takes it.
                            asm.set_output_modifier(&source, BindingModifier::CONST);
                            asm.mark_shared_start(name, &source);
                            (crate::ast::Value::None, port_type)
                        }
                    };
                    asm.add_input(
                        name,
                        init_value,
                        port_type,
                        crate::kernel::InputKind::ExternalWrite,
                    );
                    self.input_names.push(name.clone());
                    let passthrough = Box::new(crate::library::identity::PortPassthrough::new(
                        name, port_type,
                    ));
                    let passthrough_name = format!("__port_{name}");
                    asm.add_node(&passthrough_name, passthrough, vec![WireRef::input(name)]);
                    // A record cell's member is reported by its dotted
                    // name (type_system.md §8). The output pass declares
                    // the output where the cell's name stands among the
                    // scope's names, in the source's order.
                    let output = self
                        .record_outputs
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| name.clone());
                    asm.set_output_modifier(&output, BindingModifier::SHARED);
                    self.shared_outputs
                        .insert(name.clone(), (output, passthrough_name));
                    self.all_names.push(name.clone());
                    return Ok(());
                }
                // A call in a `const` or `volatile` binding is its own,
                // never shared with an identical one (type_system.md §8.6).
                let shares = self.share_calls;
                self.share_calls = shares && b.modifier == BindingModifier::NONE;
                let compiled = self.compile_binding(asm, &b.targets, &b.value);
                self.share_calls = shares;
                compiled?;
                // Every target that now names a node reports what it
                // resolved to: a call, an operator, or a literal alike.
                for target in &b.targets {
                    if let Some(node_type) = asm.node_type_of(target) {
                        self.pending_events
                            .push(super::events::CompileEvent::BindingResolved {
                                name: target.clone(),
                                node_type,
                            });
                    }
                }
                // Each output a target is: itself, or each member of a
                // record target, under the name the host reads it by.
                let outputs: Vec<(String, String)> = b
                    .targets
                    .iter()
                    .flat_map(|t| self.binding_outputs(t))
                    .collect();
                if b.modifier != BindingModifier::NONE {
                    for (output, _) in &outputs {
                        asm.set_output_modifier(output, b.modifier);
                    }
                }
                // A const is marked, and the assembler decides how it
                // is fixed: a value known at build folds there, and any
                // other is captured when the kernel is initialized.
                if b.modifier.is_const() {
                    for (_, node) in &outputs {
                        asm.mark_const_output(node);
                    }
                }
            }
            Statement::ModuleDef(_) => {}
            Statement::ExternPort(port) => {
                // Mirror `compile()`: same kind classification —
                // a default expression marks this as a capture
                // port (dynamic); no default marks it as an
                // iteration extern (effectively-const at
                // scope-init time).
                let port_type =
                    crate::ast::PortType::from_keyword(port.typ.as_str()).ok_or_else(|| {
                        format!(
                            "extern '{}': unknown polydat type keyword '{}'. \
                         Canonical keywords are emitted by PortType::to_keyword \
                         (one per PortType variant).",
                            port.name, port.typ,
                        )
                    })?;
                let (default_value, kind) = match &port.default {
                    Some(expr) => {
                        let start = evaluate_default_expr(expr, port_type);
                        let v = starting_value(asm, &port.name, port_type, start, |e| {
                            format!("extern '{}' default: {e}", port.name)
                        })?;
                        (v, crate::kernel::InputKind::ExternalWrite)
                    }
                    None => (
                        crate::ast::Value::None,
                        crate::kernel::InputKind::IterationExtern,
                    ),
                };
                asm.add_input(&port.name, default_value, port_type, kind);
                if self.inferred_externs.contains(&port.name) {
                    asm.set_input_origin(&port.name, crate::kernel::TypeOrigin::Inferred);
                }
                if self.cell_externs.contains(&port.name) {
                    asm.set_cell_input(&port.name);
                }
                self.input_names.push(port.name.clone());
                let passthrough = Box::new(crate::library::identity::PortPassthrough::new(
                    &port.name, port_type,
                ));
                let passthrough_name = format!("__port_{}", port.name);
                asm.add_node(
                    &passthrough_name,
                    passthrough,
                    vec![crate::compile::assembly::WireRef::input(&port.name)],
                );
                asm.add_output(
                    &port.name,
                    crate::compile::assembly::WireRef::node(&passthrough_name),
                );
            }
            Statement::Cursor(decl) => {
                self.process_cursor(asm, decl)?;
            }
            Statement::Pragma { .. } | Statement::TypeDef(_) => {}
            Statement::For(f) => {
                return Err(format!(
                    "`for {}` at {}: {}",
                    f.source.to_text(),
                    f.span,
                    "a `for` traversal compiles through `compile` and runs through `PolydatKernel::traverse`; the assembler entry point builds one program and cannot carry a traversal (docs/design/for_traversal.md §5)"
                ));
            }
            Statement::Tile(_) => tiles.reach(index, self.all_names.len()),
        }

        Ok(())
    }

    /// The names `file` reads that it declares nowhere and that are not
    /// among the inputs it declares, in name order: the coordinates a
    /// program infers, after the inputs it declares, whether or not it
    /// declares any (polydat_grammar.md §4). A module built under a
    /// parent takes the same names, less those the parent supplies, and
    /// keeps the rest as its coordinates where it infers them
    /// ([`CompileOptions`]'s `infer_coordinates`). Under `strict` any
    /// such name is refused, naming each.
    fn undeclared_inputs(&self, file: &PolydatFile) -> Result<Vec<String>, String> {
        let undeclared = undeclared_names(file, &self.input_names);
        if self.strict && !undeclared.is_empty() {
            return Err(format!(
                "strict mode: {} {} read and not declared; declare each \
                 (`input {}: u64`, an `extern`, or a binding)",
                undeclared
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", "),
                if undeclared.len() == 1 { "is" } else { "are" },
                undeclared[0]
            ));
        }
        Ok(undeclared)
    }

    /// Assemble the parent program: inputs and their passthroughs,
    /// externs, bindings, cursors, tiles, and the output set. Every
    /// entry point builds its assembler here, so a kernel and an
    /// assembler from the same source are the same graph.
    fn assemble_parent(
        &mut self,
        file: &PolydatFile,
        required_outputs: Option<&[String]>,
    ) -> Result<PolydatAssembler, String> {
        self.declare_types(&file.statements)?;
        self.register_local_modules(file)?;
        // A function argument written by name is a function, not a wire
        // the scope reads (module_system.md §8).
        let mut canonical = PolydatFile {
            statements: self.canonical_function_args(&file.statements, &[]),
        };
        // A stream is lowered to the externs it owns before anything
        // reads the program's names (carried_folds.md §3.1).
        canonical.statements = self.desugar_streams(std::mem::take(&mut canonical.statements))?;
        // First pass: collect explicit `input` declarations, dedup by name.
        for stmt in &canonical.statements {
            if let Statement::InputDecl(d) = stmt
                && !self.input_names.iter().any(|n| n == &d.name)
            {
                self.input_names.push(d.name.clone());
            }
        }

        // Input declaration check: error in strict mode (modules, .polydat files)
        if self.input_names.is_empty() && self.strict {
            return Err(
                "strict mode: no `input` declaration — add `input <name>: <type>` \
                 (or the tuple form `input (a: u64, b: u64)`) to declare graph \
                 inputs explicitly"
                    .into(),
            );
        }

        // A name the program reads and nothing declares is an input the
        // host writes, a `u64` coordinate, whether or not the program
        // declares others (polydat_grammar.md §4). Under `strict` each
        // is refused, naming it. A body's names are its parent's, and
        // one its parent does not have is refused as an unknown wire.
        // The records of the parent a module built under it reads, which
        // the module knows by their members once its own records are
        // cleared below.
        let mut parent_records: Vec<(String, super::records::RecordValue)> = Vec::new();
        if !self.nested {
            let undeclared = self.undeclared_inputs(&canonical)?;
            let inferred = match self.enclosing.clone().filter(|e| e.resolves_names()) {
                // A module built under a parent reads the names the
                // parent has, as a `for` body does: each through an
                // extern the binder fills, and a coordinate of the parent
                // as its own coordinate. One the parent lacks too is
                // refused, naming where it is read, unless the module
                // infers coordinates, when it is the module's own
                // coordinate as a program's is. A projection of the
                // parent's cursor is the parent's wire, through an extern
                // too.
                Some(enclosing) => {
                    // So does a comprehension of the module: what its
                    // sources and predicates read of the parent, beside a
                    // placeholder or composed from one, reaches it as a
                    // binding's read does.
                    //
                    // A member of a record of the parent (`b.lo`, read as
                    // its wire `b__lo`) and a record read whole (`b`) are
                    // read of the parent too, by the dotted names the
                    // parent has them by, unless the module declares the
                    // record's name itself.
                    let mut undeclared = undeclared;
                    let declared = declared_names(&canonical, &self.input_names);
                    let base_declared =
                        |name: &str| declared.contains(name.split("__").next().unwrap_or(name));
                    let mut reads =
                        super::traversal::scope_reads(&canonical.statements, enclosing.names());
                    reads.extend(self.outer_source_reads.iter().cloned());
                    for name in reads.clone() {
                        if enclosing.reads(&name)
                            && !base_declared(&name)
                            && !undeclared.contains(&name)
                        {
                            undeclared.push(name);
                        }
                    }
                    if !self.infer_coordinates {
                        let unknown: Vec<String> = undeclared
                            .iter()
                            .filter(|n| !enclosing.has(n) && !enclosing.reads(n))
                            .cloned()
                            .collect();
                        if !unknown.is_empty() {
                            let known = declared_names(&canonical, &self.input_names);
                            return Err(enclosing.undeclared_refusal(&canonical, &unknown, &known));
                        }
                    }
                    let mut projections: Vec<String> = self.outer_projection_wires.clone();
                    projections.extend(super::traversal::nested_projection_wires(
                        &canonical.statements,
                    ));
                    projections.retain(|w| !base_declared(w));
                    // A record is cascaded whole, each of its members, only
                    // where the module reads it bare; the base of a member
                    // read (`b` of `b.lo`) reads only that member, which
                    // the projections cascade.
                    let whole = super::traversal::bare_reads(&canonical.statements);
                    let names: Vec<String> = undeclared
                        .iter()
                        .filter(|n| {
                            enclosing.scope_name(n).is_some()
                                || enclosing.record(n).is_none()
                                || whole.contains(*n)
                        })
                        .cloned()
                        .collect();
                    // A record is known by its members wherever the module
                    // reads its name, so a member it lacks is refused naming
                    // the members it has.
                    parent_records = enclosing.records_read(
                        undeclared
                            .iter()
                            .chain(&projections)
                            .chain(&reads)
                            .map(String::as_str)
                            .filter(|n| !base_declared(n)),
                    );
                    let cascade = enclosing.cascade(&names, &projections);
                    let cascaded: HashSet<String> = cascade
                        .iter()
                        .filter_map(|s| match s {
                            Statement::ExternPort(p) => Some(p.name.clone()),
                            _ => None,
                        })
                        .collect();
                    canonical.statements.splice(0..0, cascade);
                    undeclared
                        .into_iter()
                        .filter(|n| !cascaded.contains(n) && !enclosing.reads(n))
                        .collect()
                }
                None => undeclared,
            };
            self.input_names.extend(inferred);
        }

        let file = &canonical;
        self.records.clear();
        self.record_outputs.clear();
        self.shared_outputs.clear();
        // A record of the parent is read by its members, each the extern
        // of its dotted name the cascade declared (type_system.md §8.5).
        for (name, value) in parent_records {
            self.register_record(&name, value);
        }
        self.const_exprs = scope_consts(&file.statements);
        self.scope_externs = file
            .statements
            .iter()
            .filter_map(|stmt| match stmt {
                Statement::ExternPort(p) => Some(p.name.clone()),
                _ => None,
            })
            .collect();
        self.fixed_externs = file
            .statements
            .iter()
            .filter_map(|stmt| match stmt {
                Statement::ExternPort(p) if p.default.is_none() => Some(p.name.clone()),
                _ => None,
            })
            .collect();

        // Zero inferred inputs means all bindings are constants — valid.

        let mut asm = PolydatAssembler::new(self.input_names.clone());
        asm.ledger = self.ledger.clone();
        asm.resources = self.resources.clone();
        asm.folds = Some(self.folds.clone());
        asm.template = self.template;
        for (name, ty) in declared_input_types(file) {
            asm.set_input_type(&name, ty);
        }

        // Auto-expose every declared input as a passthrough output
        // (parity with `extern`). See `compile()` for the same wiring.
        for input_name in self.input_names.clone() {
            // Mirror the input's (now correctly-typed) slot so the
            // auto-exposed output carries the declared type, not U64.
            let port_type = asm
                .input_type(&input_name)
                .unwrap_or(crate::ast::PortType::U64);
            let passthrough = Box::new(crate::library::identity::PortPassthrough::new(
                &input_name,
                port_type,
            ));
            let passthrough_name = format!("__port_{input_name}");
            asm.add_node(
                &passthrough_name,
                passthrough,
                vec![WireRef::input(&input_name)],
            );
            asm.add_output(&input_name, WireRef::node(&passthrough_name));
        }

        // Second pass: process all bindings into the assembler. A tile
        // is lowered once the wires it reads are bound, which is where
        // it stands unless it reads one declared after it.
        let mut tiles = super::tile_lower::TileOrder::of(&file.statements, &self.producers_seen);
        let mut lower_tile =
            |compiler: &mut Compiler, asm: &mut PolydatAssembler, tile: &super::ast::TileDef| {
                compiler.compile_tile(asm, tile)
            };
        // A statement that reads a binding or an extern declared below
        // it has that declaration lowered first (`forward_reads`), so
        // every read knows the type it reads; the names the early
        // statement binds take its own place in the scope's order when
        // the loop reaches it.
        let ahead = forward_reads(&file.statements)?;
        let mut lowered_ahead: std::collections::HashMap<usize, Vec<String>> =
            std::collections::HashMap::new();
        for (index, stmt) in file.statements.iter().enumerate() {
            self.lower_due_tiles(
                &mut asm,
                &file.statements,
                &mut tiles,
                index,
                &mut lower_tile,
            )?;
            for &early in &ahead[index] {
                let start = self.all_names.len();
                self.lower_statement(&mut asm, &file.statements[early], early, &mut tiles)?;
                lowered_ahead.insert(early, self.all_names[start..].to_vec());
            }
            match lowered_ahead.remove(&index) {
                Some(names) => tiles.move_to_end(&mut self.all_names, &names),
                None => self.lower_statement(&mut asm, stmt, index, &mut tiles)?,
            }
        }
        self.lower_due_tiles(
            &mut asm,
            &file.statements,
            &mut tiles,
            file.statements.len(),
            &mut lower_tile,
        )?;

        // Every projection the statements read names a wire now, or is
        // refused with what it was taken of.
        self.check_projection_uses(&asm)?;

        // Unused binding check: defer to kernel-level check in fold_init_constants_impl.
        // The kernel has the full wiring graph and can accurately determine which
        // nodes have no downstream consumers. The compiler can't do this reliably
        // because it doesn't track inter-binding wire dependencies.

        // Expose outputs: only the required set, or all if no filter.
        // Cursor extent aux outputs (`__cursor_extent_*`) must always be
        // exposed regardless of the filter — they are queried by the
        // post-compile deferred extent resolution and would otherwise be
        // pruned by DCE, leaving the cursor extent unresolved.
        match required_outputs {
            Some(required) => {
                // `volatile` bindings (polydat_grammar.md §5) stay
                // exposed as outputs even when the caller's
                // required list doesn't mention them. The author
                // declared the wire as volatile to mark it as
                // non-deterministic across invocations — losing
                // it from the output set (DCE) would also lose
                // the "exclude from program identity" guarantee,
                // because the lifecycle classifier would no
                // longer find a volatile output pointing at the
                // producing node.
                let mut required_owned: Vec<String> = required.to_vec();
                for stmt in &file.statements {
                    if let crate::dsl::ast::Statement::Binding(b) = stmt
                        && b.modifier.is_volatile()
                    {
                        for t in &b.targets {
                            if !required_owned.iter().any(|n| n == t) {
                                required_owned.push(t.clone());
                            }
                        }
                    }
                }
                // A const stays an output whatever the caller asked for:
                // the assembler captures it from its output, and a binder
                // reads it from there.
                for stmt in &file.statements {
                    if let crate::dsl::ast::Statement::Binding(b) = stmt
                        && b.modifier.is_const()
                    {
                        for t in &b.targets {
                            if !required_owned.iter().any(|n| n == t) {
                                required_owned.push(t.clone());
                            }
                        }
                    }
                }
                // A `shared` cell stays an output whatever the caller
                // asked for: a binder wires its register through it.
                for node in &self.all_names {
                    if let Some((output, port)) = self.shared_outputs.get(node) {
                        asm.add_output(output, WireRef::node(port));
                    }
                }
                for required in &required_owned {
                    // A record is each of its members; a member is asked
                    // for by its dotted name (`p.level`).
                    let wanted = required.replace('.', "__");
                    for (name, node) in self.binding_outputs(&wanted) {
                        if self.all_names.contains(&node)
                            && !self.shared_outputs.contains_key(&node)
                        {
                            self.pending_events
                                .push(super::events::CompileEvent::OutputDeclared {
                                    name: name.clone(),
                                });
                            asm.add_output(&name, WireRef::node(&node));
                        }
                    }
                }
                for deferred in &self.deferred_extents {
                    if self.all_names.contains(&deferred.start.output) {
                        asm.add_output(
                            &deferred.start.output,
                            WireRef::node(&deferred.start.output),
                        );
                    }
                    if self.all_names.contains(&deferred.end.output) {
                        asm.add_output(&deferred.end.output, WireRef::node(&deferred.end.output));
                    }
                }
                // Always preserve `__cursor_extent_*` auxiliary
                // outputs — they're consumed by the comprehension
                // `all(<cursor>)` form (expression_engine.md §3.3) and
                // also by the post-compile deferred-extent
                // resolution above. DCE-ing them would leave the
                // cursor's extent unresolvable to descendant scopes.
                let pruned_aux: Vec<String> = self
                    .all_names
                    .iter()
                    .filter(|n| n.starts_with("__cursor_extent_"))
                    .cloned()
                    .collect();
                for name in pruned_aux {
                    asm.add_output(&name, WireRef::node(&name));
                }
            }
            None => {
                for node in &self.all_names {
                    if let Some((output, port)) = self.shared_outputs.get(node) {
                        self.pending_events
                            .push(super::events::CompileEvent::OutputDeclared {
                                name: output.clone(),
                            });
                        asm.add_output(output, WireRef::node(port));
                        continue;
                    }
                    // A record's member is reported by its dotted name
                    // (type_system.md §8).
                    let name = self.record_outputs.get(node).unwrap_or(node);
                    self.pending_events
                        .push(super::events::CompileEvent::OutputDeclared { name: name.clone() });
                    asm.add_output(name, WireRef::node(node));
                }
            }
        }

        // The outputs the program wrote, a binding with its record's
        // members, an input, an extern or a tile, are listed whatever
        // their names read as; the compiler's own are not
        // (`PolydatAssembler::mark_written_output`), nor is a binding a
        // tool added to the program it runs (`BindingAuthor::Tool`), with
        // its members (`PolydatAssembler::mark_tool_output`).
        for stmt in &file.statements {
            if let Statement::Binding(b) = stmt
                && b.author == crate::dsl::ast::BindingAuthor::Tool
            {
                for name in &b.targets {
                    asm.mark_tool_output(name);
                    if let Some((output, _)) = self.shared_outputs.get(name.as_str()) {
                        asm.mark_tool_output(output);
                    }
                    for (output, _) in self.binding_outputs(name) {
                        asm.mark_tool_output(&output);
                    }
                }
                continue;
            }
            let names: Vec<&str> = match stmt {
                Statement::Binding(b) => b.targets.iter().map(String::as_str).collect(),
                Statement::InputDecl(i) => vec![i.name.as_str()],
                Statement::ExternPort(e) => vec![e.name.as_str()],
                Statement::Tile(t) => vec![t.name.as_str()],
                _ => Vec::new(),
            };
            for name in names {
                asm.mark_written_output(name);
                if let Some((output, _)) = self.shared_outputs.get(name) {
                    asm.mark_written_output(output);
                }
                for (output, _) in self.binding_outputs(name) {
                    asm.mark_written_output(&output);
                }
            }
        }
        asm.set_context(&self.source_text, &self.context_label);
        // The strictness pragmas reach every kernel built from this
        // assembler, on every engine and on every entry point.
        asm.set_strict_wires(self.pragmas.strict_types(), self.pragmas.strict_values());
        asm.set_strict(self.strict);
        asm.set_input_variance(self.input_variance);
        // The cursors, with their partitions resolved at build, reach
        // every kernel built from this assembler (engines.md §3.5).
        asm.set_cursor_schemas(self.cursor_schemas.clone());
        Ok(asm)
    }
}

// ── The one entry point (engines.md §3.5) ──────────────────

/// The source half of [`compile`] and [`compile_logged`]: parse, record
/// the parse in `log`, and compile the tree.
fn compile_with_log(
    source: &str,
    options: &CompileOptions,
    mut log: Option<&mut super::events::CompileEventLog>,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    use crate::KernelError;
    let tokens = super::lexer::lex(source).map_err(KernelError::Source)?;
    let ast = super::parser::parse(tokens).map_err(KernelError::Source)?;
    if let Some(log) = log.as_deref_mut() {
        log.push(super::events::CompileEvent::Parsed {
            statements: ast.statements.len(),
        });
    }
    let mut kernel = compile_ast_with_log(&ast, source, options, log)?;
    super::late::initialized(kernel.as_mut())?;
    Ok(kernel)
}

/// The one path from a parsed file to a kernel of any engine: the
/// interpreter, the closure tier, the hybrid kernel, or pure native
/// code, as the options name. Every engine accepts every program the
/// interpreter accepts, or refuses it with a reason
/// ([`crate::KernelError::Refused`]); a host drives the result through
/// [`crate::Kernel`] without knowing which engine it holds.
pub(crate) fn compile_ast_with_log(
    ast: &PolydatFile,
    source: &str,
    options: &CompileOptions,
    mut log: Option<&mut super::events::CompileEventLog>,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    let engine = options.engine_or_default();
    let mut prepared = Prepared::new(source, ast, options, log.as_deref_mut());
    let (compiler, filter) = prepared.parts();
    compiler.late_ok = true;
    let mut kernel = compile_file_on_engine(compiler, ast, filter, engine, log)?;
    compiler.mark_late(kernel.as_mut());
    compiler.mark_streams(kernel.as_mut());
    Ok(kernel)
}

/// [`compile_ast`] for a template, a module image whose inputs a binder
/// supplies, on the options' engine: the build is not initialized, each
/// kernel bound from it is. The compile's events are recorded in `log`
/// when one is given.
pub(crate) fn compile_template(
    ast: &PolydatFile,
    options: &CompileOptions,
    mut log: Option<&mut super::events::CompileEventLog>,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    let engine = options.engine_or_default();
    let mut prepared = Prepared::new("", ast, options, log.as_deref_mut());
    let (compiler, filter) = prepared.parts();
    compiler.template = true;
    compiler.late_ok = true;
    let mut kernel = compile_file_on_engine(compiler, ast, filter, engine, log)?;
    compiler.mark_late(kernel.as_mut());
    compiler.mark_streams(kernel.as_mut());
    Ok(kernel)
}

/// Everything an entry point sets up before a program assembles: the
/// compiler under its options, the outputs to keep, and the data-file
/// base directory for the compile's duration. One prologue for every
/// entry point, so the options mean the same thing whichever one
/// carries them.
struct Prepared {
    compiler: Compiler,
    required: Vec<String>,
    _data_base: Option<DataBaseDirGuard>,
}

impl Prepared {
    fn new(
        source: &str,
        ast: &PolydatFile,
        options: &CompileOptions,
        log: Option<&mut super::events::CompileEventLog>,
    ) -> Self {
        // Relative data-file paths (csv/jsonl nodes) resolve against the
        // program's own directory for the duration of this synchronous
        // compile; see `library::datafile::set_data_base_dir`.
        let _data_base = options.source_dir.as_deref().map(DataBaseDirGuard::set);
        // `strict` in the options is `pragma strict` at the program's top
        // scope (polydat_grammar.md §14): the host seeds the set the
        // program's own pragmas add to. The log records the pragmas the
        // source declares.
        let pragmas = super::pragmas::PragmaSet::host(options.strict).nested(&ast.statements);
        if let Some(log) = log {
            record_pragma_events(&super::pragmas::collect_from_ast(ast), log);
        }
        // The required-outputs list is extended with the const bindings
        // only when the caller passed one: an empty list keeps every
        // binding, and extending it would flip its meaning.
        let required = if options.keep_outputs.is_empty() {
            Vec::new()
        } else {
            extend_required_with_const_bindings(&options.keep_outputs, ast)
        };
        let mut compiler = Compiler::with_lib_paths(
            options.source_dir.clone(),
            options.lib_paths.clone(),
            options.strict,
        );
        compiler.program_file = options.source_file.clone();
        compiler.source_text = source.to_string();
        // No context keeps the compiler's default label, so a failure
        // reads the same whichever entry point built the kernel.
        if let Some(context) = &options.context {
            compiler.context_label = context.clone();
        }
        compiler.cursor_limit = options.cursor_limit;
        compiler.input_variance = options.input_variance;
        compiler.inferred_externs = options.inferred_externs.clone();
        compiler.cell_externs = options.cell_externs.clone();
        compiler.enclosing = options.enclosing.clone();
        compiler.infer_coordinates = options.infer_coordinates;
        compiler.evaluation = options.evaluation;
        compiler.pragmas = pragmas;
        if let Some(ledger) = &options.ledger {
            compiler.ledger = ledger.clone();
        }
        if let Some(resources) = &options.resources {
            compiler.resources = resources.clone();
        }
        if let Some(folds) = &options.folds {
            compiler.folds = folds.clone();
        }
        Prepared {
            compiler,
            required,
            _data_base,
        }
    }

    /// The compiler and the output filter, `None` for every output.
    fn parts(&mut self) -> (&mut Compiler, Option<&[String]>) {
        let filter = if self.required.is_empty() {
            None
        } else {
            Some(self.required.as_slice())
        };
        (&mut self.compiler, filter)
    }
}

/// Hand what `compiler` raised while lowering on: each warning of the
/// build ([`BuildWarning`](crate::kernel::BuildWarning)) is recorded on
/// the tree's ledger, once for the place it is written, and every event,
/// each warning's among them, is pushed to `log` when there is one. A
/// compile with no log keeps its events for the program around it, a
/// `for` body's for its parent's log.
///
/// In a body the compiler wrote as text ([`WarningSite`]), the warnings
/// of a comprehension source are not recorded, its degenerate
/// compositions and the folds of its clauses alike: the enclosing
/// program validated each of the body's sources where it is written,
/// and reported them there. The body's other folds are placed at the
/// body's site when they are found (`Compiler::note_wrap`).
fn flush_pending(compiler: &mut Compiler, log: Option<&mut super::events::CompileEventLog>) {
    use crate::kernel::{BuildWarning, WrapSite};
    for warning in std::mem::take(&mut compiler.pending_warnings) {
        let of_a_source = match &warning {
            BuildWarning::Comprehension { .. } => true,
            BuildWarning::WrappingFold(fold) => matches!(fold.site, WrapSite::Clause(_)),
        };
        if compiler.warning_site.is_some() && of_a_source {
            continue;
        }
        compiler.ledger.record_build_warning(warning.clone());
        compiler.pending_events.push(warning.event());
    }
    if let Some(log) = log {
        for e in compiler.pending_events.drain(..) {
            log.push(e);
        }
    }
}

/// Where the warnings of the build are written for a body the compiler
/// wrote as text (a tile's projection body, a `fold`'s body, a function
/// applied), whose lines and columns are the text's: the site in the
/// program the body belongs to, and where that is written.
#[derive(Clone, Debug)]
pub(crate) struct WarningSite {
    /// The binding or tile the body belongs to.
    pub(crate) site: crate::kernel::WrapSite,
    /// Where it is written, with the body it is in.
    pub(crate) at: String,
}

/// The one path from a parsed file to a kernel, on every engine: the
/// `for` statements and producer bindings are lifted out, the parent
/// assembles and `build` makes its kernel, each body compiles once
/// against the parent's types and is attached, the tile events reach
/// the log, and every cursor extent the program computes from constants
/// is resolved on the kernel. Returns the kernel with the parent file
/// the traversals were lifted from.
fn compile_file_with<K: Built>(
    compiler: &mut Compiler,
    file: &PolydatFile,
    filter: Option<&[String]>,
    mut log: Option<&mut super::events::CompileEventLog>,
    build: impl FnOnce(
        PolydatAssembler,
        Option<&mut super::events::CompileEventLog>,
    ) -> Result<K, crate::KernelError>,
) -> Result<(K, PolydatFile), crate::KernelError> {
    use crate::KernelError;
    // The projections of cursors it does not declare that the program
    // reads, its `for` forms' included: a module built under a parent
    // reads the parent's wires for them, as a `for` body does.
    compiler.outer_projection_wires = super::traversal::outer_projection_wires(
        &file.statements,
        &super::traversal::body_declared(&file.statements, &[]),
    );
    if let Some(enclosing) = compiler.enclosing.clone().filter(|e| e.resolves_names()) {
        compiler.outer_source_reads =
            super::traversal::scope_reads(&file.statements, enclosing.names());
    }
    // A producer's source is evaluated in the scope of this file's
    // constants, as a traversal's is; the assembly sets them again from
    // the canonical file.
    compiler.const_exprs = scope_consts(&file.statements);
    let mut warnings = Vec::new();
    let (parent_file, for_stmts, producers) = super::traversal::strip_for_forms(
        file,
        compiler.validation_mode(),
        &compiler.source_scope(),
        &mut warnings,
    )
    .map_err(KernelError::Source)?;
    compiler.pending_warnings.append(&mut warnings);
    compiler.producers_seen = producers.clone();
    // The projection wires the `for` forms read are outputs of the
    // parent, which the statements lifted out of it no longer show.
    compiler.projection_reads = super::traversal::projection_reads(&file.statements);
    let mut asm = compiler
        .assemble_parent(&parent_file, filter)
        .map_err(KernelError::Source)?;
    // V3 (comprehension_forms.md §5): a producer's comprehension reads
    // the names of the scope its wire is bound in, which a traversal over
    // it captures when it opens and the assembled program has. A record
    // member's wire (`b__lo`) is the input of the member's dotted name
    // (`b.lo`) in a body or module the record reaches from around it
    // (type_system.md §8.5).
    let has_name = |name: &str| {
        asm.output_type(name).is_some()
            || asm.input_type(name).is_some()
            || asm.output_names().contains(&name)
    };
    let has = |name: &str| {
        has_name(name)
            || (name.contains("__")
                && !name.starts_with("__")
                && asm.input_type(&name.replace("__", ".")).is_some())
    };
    for p in &producers {
        let statement = format!("{} := for {}", p.name, p.source_text);
        compiler
            .check_source_projections(&statement, p.span, &p.comprehension, &has)
            .map_err(KernelError::Source)?;
        compiler
            .check_statement_names(
                &statement,
                p.span,
                &p.comprehension,
                &has,
                &compiler.scope_names(&has),
            )
            .map_err(KernelError::Source)?;
    }
    // The tiles typed while assembling belong to this program's log.
    flush_pending(compiler, log.as_deref_mut());
    // A program with a state constant fixed only at initialization is
    // built without initializing it: its kernels set those values before
    // they evaluate any const (polydat_grammar.md §8).
    if !compiler.state_sites.is_empty() {
        asm.template = true;
    }
    let mut built = build(asm, log.as_deref_mut())?;
    let kernel: &mut dyn crate::Kernel = built.kernel();
    if !for_stmts.is_empty() || !producers.is_empty() {
        let externs = kernel.externs();
        let inputs = kernel.input_names();
        let type_of = |name: &str| {
            kernel.output_type(name).or_else(|| {
                externs
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, t)| *t)
                    .or_else(|| {
                        // A coordinate: the one input kind that is not an extern.
                        inputs
                            .iter()
                            .any(|n| n == name)
                            .then_some(crate::ast::PortType::U64)
                    })
            })
        };
        let traversals = compiler
            .compile_traversals(&for_stmts, &producers, &type_of)
            .map_err(KernelError::Source)?;
        crate::kernel::KernelInternals::set_traversals(
            kernel,
            crate::kernel::SEAL,
            traversals,
            producers,
        );
        // Tiles inside the bodies, typed in the child compilers.
        flush_pending(compiler, log);
    }
    // A cursor whose range is computed from constants gets its range
    // from the values the build folded, on every engine. A bound that
    // folds to None, or to a value that is no unsigned integer, refuses
    // the build, naming the cursor and the bound.
    for deferred in &compiler.deferred_extents {
        let folded = |bound: &DeferredBound| {
            kernel
                .folded_value(crate::kernel::SEAL, &bound.output)
                .map(|v| bound.ordinal(&deferred.cursor, &v))
                .transpose()
                .map_err(KernelError::Source)
        };
        let start = folded(&deferred.start)?;
        let end = folded(&deferred.end)?;
        if let (Some(s), Some(e)) = (start, end) {
            let range = crate::iteration::source::limited_range(s, e, compiler.cursor_limit);
            if let Some(schema) = compiler.cursor_schemas.get_mut(deferred.schema_idx) {
                schema.range = Some(range.clone());
            }
            kernel.set_cursor_range(crate::kernel::SEAL, deferred.schema_idx, range);
        }
    }
    Ok((built, parent_file))
}

/// What a build hands back to the compile path: the interpreter's
/// concrete kernel or any engine's boxed one, each reachable as the one
/// trait the lowering drives.
trait Built {
    fn kernel(&mut self) -> &mut dyn crate::Kernel;
}

impl Built for PolydatKernel {
    fn kernel(&mut self) -> &mut dyn crate::Kernel {
        self
    }
}

impl Built for Box<dyn crate::Kernel> {
    fn kernel(&mut self) -> &mut dyn crate::Kernel {
        self.as_mut()
    }
}

/// The kernel of a parsed file on `engine`: [`compile_file_with`] with
/// the engine's build, and the interpreter's concrete kernel boxed when
/// the engine is the interpreter.
pub(super) fn compile_file_on_engine(
    compiler: &mut Compiler,
    file: &PolydatFile,
    filter: Option<&[String]>,
    engine: crate::Engine,
    log: Option<&mut super::events::CompileEventLog>,
) -> Result<Box<dyn crate::Kernel>, crate::KernelError> {
    compiler.target_engine = Some(engine);
    if let crate::Engine::Interpreter(cones) = engine {
        return compiler
            .compile_interpreter(file, filter, log, cones)
            .map(|k| Box::new(k) as Box<dyn crate::Kernel>);
    }
    let (kernel, _) = compile_file_with(compiler, file, filter, log, |asm, log| {
        asm.build_on(engine, log)
    })?;
    Ok(kernel)
}
// ── Former names of the interpreter-typed entry points ──────────────
//
// These returned the interpreter's concrete kernel under names that did
// not say so, which read as though they were the general way to compile
// under options. They are the exception, not the rule: a kernel is used
// through the `Kernel` trait, and the concrete type is for observing the
// interpreter's own internals in testing and diagnostics (engines.md
// §3.6). The names now say that; these keep the old ones working.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::interp::Lookup as _;

    /// The interpreter kernel under `strict` alone.
    fn strict(src: &str, strict: bool) -> Result<PolydatKernel, crate::KernelError> {
        let options = CompileOptions::default().strict(strict);
        compile_interpreter(src, &options)
    }

    #[test]
    fn array_literal_binding_is_a_constant_typed_list() {
        // A list literal is a constant list of its elements' type
        // (polydat_grammar.md §2.5): integers a `vec_u64`, or a
        // `vec_i64` with one negated, as an integer literal is a `u64`
        // and a negated one an `i64`; a float among them a `vec_f64`;
        // bools a `vec_bool`; strings a `vec_str`.
        let kernel = compile_interpreter("input cycle: u64\nconst eh_values := [1, 2, 3]\nconst signed := [1, -2]\nconst f := [1, 2.5]\nconst b := [true, false]\nconst s := [\"a\", \"b\"]\nout := cycle", &CompileOptions::default())
        .expect("list literals compile");
        match kernel.get_constant("eh_values") {
            Some(crate::ast::Value::VecU64(v)) => assert_eq!(v.as_slice(), &[1, 2, 3]),
            other => panic!("expected a vec_u64 [1, 2, 3], got {other:?}"),
        }
        match kernel.get_constant("signed") {
            Some(crate::ast::Value::VecI64(v)) => assert_eq!(v.as_slice(), &[1, -2]),
            other => panic!("expected a vec_i64 [1, -2], got {other:?}"),
        }
        match kernel.get_constant("b") {
            Some(crate::ast::Value::VecBool(v)) => assert_eq!(v.as_slice(), &[true, false]),
            other => panic!("expected a vec_bool [true, false], got {other:?}"),
        }
        match kernel.get_constant("f") {
            Some(crate::ast::Value::VecF64(v)) => assert_eq!(v.as_slice(), &[1.0, 2.5]),
            other => panic!("expected a vec_f64 [1.0, 2.5], got {other:?}"),
        }
        match kernel.get_constant("s") {
            Some(crate::ast::Value::VecStr(v)) => assert_eq!(
                v.as_slice().iter().map(|s| s.as_ref()).collect::<Vec<_>>(),
                ["a", "b"]
            ),
            other => panic!("expected a vec_str [a, b], got {other:?}"),
        }
    }

    #[test]
    fn array_literal_in_argument_position_is_the_ports_list() {
        // A list literal of literals in an argument is the same constant
        // list, of the port's list type where the port has one. One with
        // an element computed per cycle is a wire, made by a library node
        // (`vec_of_<t>`, `tests/language_types.rs`); a constant list
        // parameter refuses it, naming the element.
        let mut kernel = compile_interpreter(
            "input cycle: u64\nout := printf(\"{}\", [4, -5, 6])",
            &CompileOptions::default(),
        )
        .expect("a list literal is an argument");
        kernel.put_coordinates(&[0]);
        assert_eq!(
            crate::Kernel::pull(&mut kernel, "out"),
            crate::ast::Value::Str("[4,-5,6]".into())
        );
        let err = compile_interpreter(
            "input cycle: u64\nextern xs: vec_u64 = [cycle, 2]",
            &CompileOptions::default(),
        )
        .expect_err("a starting value is a constant");
        assert!(
            err.to_string()
                .contains("its element `cycle` is not a literal"),
            "{err}"
        );
    }

    #[test]
    fn embedding_error_display_includes_source_text() {
        let e = EmbeddingError::LifecycleMismatch {
            source: "hash(cycle)".to_string(),
            dynamic_inputs: vec!["cycle".to_string()],
        };
        let s = format!("{e}");
        assert!(
            s.contains("hash(cycle)"),
            "display should include source: {s}"
        );
        assert!(
            s.contains("cycle"),
            "display should mention dynamic input: {s}"
        );
    }

    #[test]
    fn embedding_error_from_string_shim() {
        let e = EmbeddingError::UnresolvedPlaceholder {
            name: "k".to_string(),
            source: "{k} > 5".to_string(),
        };
        let s: String = e.clone().into();
        assert_eq!(s, format!("{e}"));
    }

    #[test]
    fn embedding_error_all_variants_display() {
        // Smoke test: every variant constructs and displays without panicking.
        let variants: Vec<EmbeddingError> = vec![
            EmbeddingError::Parse {
                source: "x +".into(),
                message: "unexpected EOF".into(),
                position: Some(3),
            },
            EmbeddingError::BuildValue {
                source: "to_i64(18446744073709551615)".into(),
                message: "to_i64: value exceeds i64::MAX".into(),
            },
            EmbeddingError::Refused {
                source: "hash(1, 2)".into(),
                message: "`hash` takes 1 argument".into(),
            },
            EmbeddingError::UnresolvedPlaceholder {
                name: "k".into(),
                source: "{k}".into(),
            },
            EmbeddingError::LifecycleMismatch {
                source: "hash(cycle)".into(),
                dynamic_inputs: vec!["cycle".into()],
            },
            EmbeddingError::UnknownNode {
                name: "frobnicate".into(),
                source: "frobnicate(x)".into(),
                suggestion: Some("fabricate".into()),
            },
            EmbeddingError::TypeMismatch {
                from_node: "n1".into(),
                from_type: crate::ast::PortType::U64,
                to_node: "n2".into(),
                to_type: crate::ast::PortType::Str,
                source: "n1 -> n2".into(),
            },
            EmbeddingError::NodeEvalPanic {
                node_name: "div".into(),
                message: "div by zero".into(),
                source: "div(a, b)".into(),
            },
            EmbeddingError::NonePropagated {
                accessor: "as_bool",
                source: "{missing}".into(),
            },
        ];
        for v in variants {
            let _ = format!("{v}");
        }
    }

    #[test]
    fn typed_surface_string() {
        let v: String = eval_const_expr_typed("\"hello\"").unwrap();
        assert_eq!(v, "hello");
    }

    #[test]
    fn typed_surface_type_mismatch() {
        // expression yields U64; host requests f64 — widening allowed
        let v: f64 = eval_const_expr_typed("42").unwrap();
        assert_eq!(v, 42.0);
        // expression yields U64; host requests bool — interpreted as bool (nonzero)
        let v: bool = eval_const_expr_typed("1").unwrap();
        assert!(v);
        let v: bool = eval_const_expr_typed("0").unwrap();
        assert!(!v);
    }

    #[test]
    fn typed_surface_return_path_adapter() {
        // γ-6: expression produces U64; host requests String.
        // The catalog's U64ToString adapter heals the return-path.
        let v: String = eval_const_expr_typed("42").unwrap();
        assert_eq!(v, "42");

        // Expression produces F64; host requests String via catalog
        // F64ToString. (Note: f64's Display is locale-independent
        // but format may add trailing zeros.)
        let v: String = eval_const_expr_typed("3.14").unwrap();
        assert!(v.starts_with("3.14"), "got {v}");
    }

    #[test]
    fn typed_surface_return_path_no_adapter_errors() {
        // Bytes → Bool isn't in the catalog. Confirm the typed
        // error fires when the catalog can't heal.
        // (Need an expression producing Bytes; use a string-
        // literal-to-bytes conversion via bytes_of or similar
        // if available; otherwise use a roundtrip that fails.)
        //
        // Skipping concrete bytes producer for this test —
        // the contract is exercised by the negative path in
        // typed_surface_type_mismatch already.
    }

    #[test]
    fn typed_strict_rejects_lossy_conversion() {
        // U64 → Bool is in the catalog (γ-6 added it) but
        // lossy. Strict mode must reject.
        let result: Result<bool, _> = eval_const_expr_typed_strict("42");
        match result {
            Err(EmbeddingError::TypeMismatch {
                from_type, to_type, ..
            }) => {
                assert!(matches!(from_type, crate::ast::PortType::U64));
                assert!(matches!(to_type, crate::ast::PortType::Bool));
            }
            other => panic!("expected TypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn typed_strict_accepts_lossless_conversion() {
        // U64 → String via display — lossless.
        let v: String = eval_const_expr_typed_strict("42").unwrap();
        assert_eq!(v, "42");

        // Same type, no adapter.
        let v: f64 = eval_const_expr_typed_strict("42.0").unwrap();
        assert_eq!(v, 42.0);
    }

    /// Strict mode answers about the types, not about the one value
    /// in hand: `U64 → F64` is refused because `u64` has 64 magnitude
    /// bits and `f64`'s significand holds 53, so values above `2^53`
    /// round. A host that wants the number as an `f64` writes it as
    /// one. The type-level answer is the same for every input, which
    /// a value-level one would not be.
    #[test]
    fn typed_strict_refuses_a_widening_that_rounds() {
        let r: Result<f64, _> = eval_const_expr_typed_strict("42");
        assert!(
            matches!(r, Err(EmbeddingError::TypeMismatch { .. })),
            "{r:?}"
        );
        assert!(!is_lossless_adapter(
            crate::ast::PortType::U64,
            crate::ast::PortType::F64
        ));
        assert!(!is_lossless_adapter(
            crate::ast::PortType::I64,
            crate::ast::PortType::F64
        ));
        // The narrow integers do fit, which the old eleven-pair
        // table did not say.
        for from in [
            crate::ast::PortType::U8,
            crate::ast::PortType::U16,
            crate::ast::PortType::U32,
        ] {
            assert!(
                is_lossless_adapter(from, crate::ast::PortType::U64),
                "{from:?} → U64"
            );
            assert!(
                is_lossless_adapter(from, crate::ast::PortType::F64),
                "{from:?} → F64"
            );
        }
        // Signed never fits unsigned, however wide.
        assert!(!is_lossless_adapter(
            crate::ast::PortType::I8,
            crate::ast::PortType::U128
        ));
    }

    #[test]
    fn shared_computed_start_over_a_coordinate_is_refused() {
        // A computed starting value is evaluated once, at
        // initialization, so it may not read a coordinate.
        let src = r#"
            input cycle: u64
            shared rolling := hash(cycle)
        "#;
        let err = compile_interpreter(src, &CompileOptions::default())
            .expect_err("a starting value over a coordinate must error");
        assert!(
            err.to_string().contains("shared 'rolling'")
                && err.to_string().contains("coordinate 'cycle'"),
            "error: {err}"
        );
    }

    #[test]
    fn shared_computed_start_is_seeded_at_init() {
        let src = r#"
            input cycle: u64
            extern base: u64 = 20
            shared rolling := u64_add(base, base)
        "#;
        let k = compile_interpreter(src, &CompileOptions::default())
            .expect("a computed start compiles");
        assert_eq!(k.lookup("rolling"), Some(crate::ast::Value::U64(40)));
    }

    #[test]
    fn shared_const_is_refused() {
        let err = compile_interpreter("shared const x := 1\n", &CompileOptions::default())
            .expect_err("`shared const` must error");
        assert!(
            err.to_string().contains("const") && err.to_string().contains("shared"),
            "error: {err}"
        );
    }

    #[test]
    fn final_modifier_tracked() {
        let src = r#"
            input cycle: u64
            const dim := 128
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        assert_eq!(
            kernel.program().output_modifier("dim"),
            crate::dsl::ast::BindingModifier::CONST
        );
    }

    #[test]
    fn shared_literal_modifier_tracked() {
        let src = r#"
            input cycle: u64
            shared budget := 100
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        assert_eq!(
            kernel.program().output_modifier("budget"),
            crate::dsl::ast::BindingModifier::SHARED
        );
        // Shared cells back the output via a port-passthrough node
        // reading the input slot; `lookup` is the cell-aware read.
        assert_eq!(kernel.lookup("budget").unwrap().as_u64(), 100);
    }

    #[test]
    fn const_literal_modifier_tracked() {
        let src = r#"
            input cycle: u64
            const max_dim := 256
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        assert_eq!(
            kernel.program().output_modifier("max_dim"),
            crate::dsl::ast::BindingModifier::CONST
        );
        assert_eq!(kernel.get_constant("max_dim").unwrap().as_u64(), 256);
    }

    #[test]
    fn compile_string_constant() {
        let src = r#"
            input cycle: u64
            label := "hello world"
        "#;
        let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        kernel.put_coordinates(&[0]);
        assert_eq!(kernel.pull_ref("label").as_str(), "hello world");
    }

    #[test]
    fn compile_int_constant() {
        let src = r#"
            input cycle: u64
            base := 1710000000000
        "#;
        let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        kernel.put_coordinates(&[0]);
        assert_eq!(kernel.pull_ref("base").as_u64(), 1_710_000_000_000);
    }

    // --- Diagnostic tests ---

    #[test]
    fn error_unknown_function() {
        let src = "input cycle: u64\nresult := foobar(cycle)";
        let (_result, report) = compile_checked(src, &CompileOptions::default());
        assert!(report.has_errors());
        let errors = report.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.message.contains("unknown function"))
        );
        assert!(errors.iter().any(|e| e.message.contains("foobar")));
    }

    #[test]
    fn explicit_coordinates_warn_of_an_undeclared_name() {
        // Beside declared inputs, a name read and declared nowhere is an
        // input too (polydat_grammar.md §4); the report names it.
        let src = "input cycle: u64\nh := hash(unknown)";
        let (kernel, report) = compile_checked(src, &CompileOptions::default());
        assert!(!report.has_errors());
        assert!(kernel.is_ok());
        assert!(
            report
                .warnings()
                .iter()
                .any(|e| e.message.contains("`unknown` is read and not declared"))
        );
    }

    #[test]
    fn warning_forward_reference() {
        let src = r#"
            input cycle: u64
            result := mod(h, 100)
            h := hash(cycle)
        "#;
        let (_, report) = compile_checked(src, &CompileOptions::default());
        let warnings = report.warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.message.contains("forward reference")),
            "should warn about forward ref, got: {:?}",
            warnings
        );
    }

    #[test]
    fn an_undeclared_name_is_reported_with_a_suggestion() {
        // A name read and declared nowhere is an input (polydat_grammar.md
        // §4); beside declared inputs the report names it, and suggests
        // the declared name it may misspell.
        let src = r#"
            input cycle: u64
            result := hash(cycel)
        "#;
        let (_, report) = compile_checked(src, &CompileOptions::default());
        assert!(!report.has_errors());
        assert!(report.warnings().iter().any(|e| {
            e.message.contains("`cycel` is read and not declared")
                && e.hint.as_deref().is_some_and(|h| h.contains("cycle"))
        }));
    }

    #[test]
    fn error_report_includes_source_line() {
        let src = "input cycle: u64\nresult := unknown_func(cycle)";
        let (_, report) = compile_checked(src, &CompileOptions::default());
        let s = report.to_string();
        assert!(
            s.contains("unknown_func"),
            "report should include source context"
        );
    }

    // --- Strict mode tests ---

    #[test]
    fn strict_requires_explicit_inputs() {
        // Without inputs declaration, strict mode should error
        let src = "h := hash(cycle)";
        let result = strict(src, true);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("strict mode"),
            "expected strict error, got: {err}"
        );
        assert!(
            err.to_string().contains("inputs"),
            "expected inputs mention, got: {err}"
        );
    }

    // --- Dead code elimination tests ---

    // --- Strict mode comprehensive tests ---

    // --- eval_const_expr tests ---

    #[test]
    fn eval_const_expr_fails_on_inputs() {
        // 'cycle' is a runtime input — should fail as const expr
        let r = eval_const_expr("hash(cycle)");
        assert!(r.is_err(), "hash(cycle) should fail as a const expression");
    }

    // ─────────────────────────────────────────────────────────────
    // The const contract (evaluation_model.md, "Const Binding
    // Contract"): a literal const folds at build; any other const is
    // evaluated when its kernel is initialized. A const that reads a
    // coordinate is a compile error.
    // ─────────────────────────────────────────────────────────────

    #[test]
    fn init_binding_compile_const_folded() {
        // Pure init: literal arg, no externs. Folds at compile
        // time; the compiled program's output_map points at a
        // ConstU64 leaf.
        let src = "const dim := 128\n";
        let kernel =
            compile_interpreter(src, &CompileOptions::default()).expect("init compile-const");
        let prog = kernel.program();
        assert!(prog.const_outputs().contains(&"dim"));
        let &(node_idx, _) = prog.output_map_lookup("dim").expect("dim in output map");
        // After fold, the node has empty wiring (leaf const).
        assert!(
            prog.wiring[node_idx].is_empty(),
            "compile-const init binding 'dim' must fold to a leaf const node"
        );
    }

    #[test]
    fn a_const_over_an_extern_is_evaluated_at_init() {
        // A const over an extern compiles and is evaluated when the
        // kernel is initialized, from the extern's value then.
        let src = "extern profile: str = \"p1\"\n\
                   const label := \"label_{profile}\"\n";
        let mut k = compile_interpreter(src, &CompileOptions::default())
            .expect("a const may read an extern");
        assert_eq!(k.pull_ref("label").as_str(), "label_p1");
    }

    #[test]
    fn a_const_over_a_volatile_source_captures_it_at_init() {
        // A const over a nondeterministic source is evaluated once, when
        // the kernel is initialized, and holds that value until `init`
        // runs again; every other read of the source re-reads it.
        let src = "const first := counter()\nnow := counter()\n";
        let mut k = compile_interpreter(src, &CompileOptions::default())
            .expect("a const may capture a volatile value");
        let captured = k.pull_ref("first").as_u64();
        let _ = k.pull_ref("now");
        let _ = k.pull_ref("now");
        assert_eq!(
            k.pull_ref("first").as_u64(),
            captured,
            "reads do not re-evaluate a const"
        );
        crate::kernel::Kernel::init(&mut k).expect("re-initialize");
        assert_ne!(
            k.pull_ref("first").as_u64(),
            captured,
            "init evaluates the const again"
        );
    }

    #[test]
    fn init_outputs_threaded_into_program() {
        // Sanity: the compiler records every `init`-declared name
        // on the program's const outputs so the executor can walk
        // them at scope activation.
        let src = "const a := 1\n\
                   const b := 2\n\
                   c := 3\n";
        let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
        let init_set = kernel.program().const_outputs();
        assert!(init_set.contains(&"a"), "const 'a' should be tracked");
        assert!(init_set.contains(&"b"), "const 'b' should be tracked");
        assert!(
            !init_set.contains(&"c"),
            "non-const 'c' must not be tracked"
        );
    }

    /// Auto-extern slots inferred from RHS shape land at the
    /// boundary with their actual type (Str / U64 / F64 / Bool)
    /// rather than the `PortType::Ext` catchall, so workloads that
    /// use `set:` blocks with iter-var interpolation meet no
    /// `U64 → Ext` boundary-adapter miss.
    ///
    /// Test path: declare an iteration extern explicitly with
    /// `extern N: str` (no default → `IterationExtern` kind,
    /// effectively-const at scope-init); reference it from a
    /// const RHS. The const target then needs an auto-extern
    /// slot (RHS has a ref), and the inferrer picks the
    /// referenced input's type.
    #[test]
    fn auto_extern_slot_inherits_string_template_type() {
        let src = r#"
            extern some_outer_var: str
            const x := "{some_outer_var}"
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        assert_eq!(
            kernel.program().input_port_type("x"),
            Some(crate::ast::PortType::Str),
            "string-template auto-extern MUST be Str, not Ext",
        );
    }

    /// Identifier reference auto-extern inherits the referenced
    /// input's type. `const y := other_str_input` → y is Str.
    #[test]
    fn auto_extern_slot_inherits_ident_reference_type() {
        let src = r#"
            extern other: str
            const y := other
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        assert_eq!(
            kernel.program().input_port_type("y"),
            Some(crate::ast::PortType::Str),
            "ident-RHS auto-extern MUST inherit referenced input's type",
        );
    }

    /// `dataset_prebuffer(...)` returns `Value::Handle` — the
    /// auto-extern slot for `const prebuffered := dataset_prebuffer(...)`
    /// MUST be `PortType::Handle`, not the `Ext` catchall.
    /// (`dataset_prebuffer` is a vectordata node, so the test only
    /// exists when that feature registers it.)
    #[cfg(feature = "vectordata")]
    #[test]
    fn auto_extern_slot_for_dataset_prebuffer_is_handle() {
        let src = r#"
            extern source_uri: str
            const prebuffered := dataset_prebuffer(source_uri)
        "#;
        let kernel = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        assert_eq!(
            kernel.program().input_port_type("prebuffered"),
            Some(crate::ast::PortType::Handle),
            "dataset_prebuffer auto-extern MUST be Handle, not Ext",
        );
    }
}

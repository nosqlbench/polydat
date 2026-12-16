// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The `polydat` binary: a harness that compiles, explains, and runs
//! Polydat programs.
//!
//! Optional behaviors are graph transforms, not runtime decorators.
//! `--emit` appends a `volatile` `emit_row` binding to the program so
//! row emission is an ordinary side-channel node with access to the
//! local scope, and one that runs at every pull: a run emits one row
//! per cycle whether or not any selected value changed. Timing and statistics wrap the run from outside, since they
//! measure the kernel rather than participate in it.

mod feed;
mod instructions;
mod perf;
mod placement;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand, ValueEnum};
use polydat::ast::Slot;
use polydat::dsl::ast::PolydatFile;
use polydat::dsl::ast::TileOptions;
use polydat::dsl::ast::{Statement, WireModifier};
use polydat::dsl::events::{CompileEvent, CompileEventLog};
use polydat::dsl::transform::{assign_values, declared_wires, parse_assignment};
use polydat::dsl::{CompileOptions, compile_ast_logged};
use polydat::iteration::cursor_partition::{Partition, cursor_over_partitions_on};
use polydat::kernel::activation::Activation;
use polydat::kernel::{BuildWarning, CompileLedger, FoldRecord};
use polydat::kernel::{PolydatProgram, WireSource, extract_manifest};
use polydat::library::emit::{self, EmitFormat};
use polydat::library::support::audit::{self, LogLevel};
use polydat::{Engine as KernelEngine, EnginePlan, JitMode, Kernel, Provenance};

#[derive(Parser)]
#[command(
    name = "polydat",
    version,
    about = "Compile, explain, and run Polydat programs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compile a program and run cycles through it.
    Run(Box<RunArgs>),
    /// Compile a program and report diagnostics without running it.
    Check(CheckArgs),
    /// Narrate how the compiler realizes a program, phase by phase.
    Explain(ExplainArgs),
    /// Render the program graph as DOT, Mermaid, or SVG.
    Viz(VizArgs),
    /// Measure programs on every engine, from a suite, or pair this
    /// binary against another one round by round.
    Perf(perf::PerfArgs),
}

#[derive(Args, Clone)]
struct CompileArgs {
    /// Path to the `.polydat` source file.
    file: PathBuf,
    #[command(flatten)]
    flags: CompileFlags,
    #[command(flatten)]
    engines: EngineArgs,
}

/// The compile flags every command that compiles a program takes: `run`,
/// `check`, `explain` and `viz`, each meaning the same on all four.
#[derive(Args, Clone)]
struct CompileFlags {
    /// Directory searched for `.polydat` modules. Repeatable.
    #[arg(long = "lib", value_name = "DIR")]
    libs: Vec<PathBuf>,
    /// Compile strictly: reject implicit type coercions, require explicit
    /// inputs, and apply `pragma strict` at the program's top scope.
    #[arg(long)]
    strict: bool,
    /// Keep only these outputs, what they depend on, and every `const`
    /// binding; every binding when none is named. Repeatable.
    #[arg(long = "keep", value_name = "NAME")]
    keep: Vec<String>,
    /// Default hole delimiters for tiles that declare none of their own:
    /// `--tile-delims '<%' '%>'`. A tile body is raw text until it is
    /// read, and these say how to read it, so they are given to the
    /// parse rather than applied to the program afterwards.
    #[arg(long = "tile-delims", num_args = 2, value_names = ["OPEN", "CLOSE"])]
    tile_delims: Vec<String>,
    /// Default directive sigil for tiles that declare none of their own.
    #[arg(long = "tile-sigil", value_name = "SIGIL")]
    tile_sigil: Option<String>,
}

/// The engine flags, one group for every command that builds a program:
/// `run`, `check`, `explain` and `viz` build on one engine, and `perf`
/// measures each engine named ([`kernel_engine`] reads them, so a value
/// means the same engine on every command).
#[derive(Args, Clone, Default)]
struct EngineArgs {
    /// Execution engine: `auto` is the build's default, native code
    /// where the build has it and closures otherwise; `interpreter`,
    /// `closures`, `native`, and `pure-native` name one. `pure-native`
    /// calls a node's kit where it has no native lowering and refuses
    /// the program when a node has neither, where `native` runs that
    /// node's closure. `perf` takes it repeated, or as a comma-separated
    /// list, to measure several; every other command takes one.
    #[arg(
        long = "engine",
        value_enum,
        value_delimiter = ',',
        value_name = "ENGINE"
    )]
    engines: Vec<Engine>,
    /// Provenance mode of a compiled engine: how much work a cycle whose
    /// inputs repeat skips. `auto`, the default, lets the selector
    /// choose.
    #[arg(long, value_enum)]
    provenance: Option<ProvenanceArg>,
    /// Native cones in the interpreter's program: the one `--engine
    /// interpreter` runs and the one `explain` describes. `auto` is the
    /// default. `--stats` reports the run engine's placement, and the
    /// program's size is the same whatever the cones.
    #[arg(long, value_enum)]
    cones: Option<Cones>,
}

/// The kernel engine `engine` names with `provenance` and `cones`:
/// `auto` the build's default engine, `interpreter` the interpreter with
/// the cones `cones` says and nothing else, and each compiled engine
/// with `provenance`. Every command reads its engine flags through this,
/// so `--engine interpreter` means the same on `run` and `perf`.
fn kernel_engine(engine: Engine, provenance: ProvenanceArg, cones: Cones) -> KernelEngine {
    let provenance = match provenance {
        ProvenanceArg::Auto => Provenance::Auto,
        ProvenanceArg::Raw => Provenance::Raw,
        ProvenanceArg::Push => Provenance::Push,
        ProvenanceArg::Pull => Provenance::Pull,
        ProvenanceArg::PushPull => Provenance::PushPull,
    };
    let cones = match cones {
        Cones::Off => JitMode::Off,
        Cones::Force => JitMode::Force,
        Cones::Auto => JitMode::Auto,
    };
    match engine {
        Engine::Auto => match KernelEngine::default() {
            KernelEngine::Native(_) => KernelEngine::Native(provenance),
            KernelEngine::Closures(_) => KernelEngine::Closures(provenance),
            other => other,
        },
        Engine::Interpreter => KernelEngine::Interpreter(cones),
        Engine::Closures => KernelEngine::Closures(provenance),
        Engine::Native => KernelEngine::Native(provenance),
        Engine::PureNative => KernelEngine::PureNative(provenance),
    }
}

impl EngineArgs {
    /// The provenance mode named, `auto` when none.
    fn provenance(&self) -> ProvenanceArg {
        self.provenance.unwrap_or(ProvenanceArg::Auto)
    }

    /// The interpreter's cone mode named, `auto` when none.
    fn cone_mode(&self) -> Cones {
        self.cones.unwrap_or(Cones::Auto)
    }

    /// The one engine a command that builds on one engine runs: what
    /// `--engine`, `--provenance`, and `--cones` name
    /// ([`kernel_engine`]), the build's default when no engine is
    /// named. More than one engine is for `perf`.
    fn one(&self) -> Result<KernelEngine, String> {
        let engine = match self.engines.as_slice() {
            [] => Engine::Auto,
            [one] => *one,
            _ => {
                return Err(
                    "`--engine` names one engine here; `polydat perf` measures several".into(),
                );
            }
        };
        Ok(kernel_engine(engine, self.provenance(), self.cone_mode()))
    }

    /// How much of the interpreter's program is fused into cones: what
    /// `--cones` says, and nothing else. The engine and the cone mode
    /// are separate choices, each with its own flag.
    fn cones(&self) -> JitMode {
        match kernel_engine(Engine::Interpreter, self.provenance(), self.cone_mode()) {
            KernelEngine::Interpreter(mode) => mode,
            _ => unreachable!("the interpreter is the interpreter"),
        }
    }
}

impl CompileFlags {
    /// The host's tile defaults, when any were given.
    fn tile_defaults(&self) -> Option<TileOptions> {
        if self.tile_delims.is_empty() && self.tile_sigil.is_none() {
            return None;
        }
        let mut opts = TileOptions::default();
        if let [open, close] = self.tile_delims.as_slice() {
            opts.open = open.clone();
            opts.close = close.clone();
        }
        if let Some(s) = &self.tile_sigil {
            opts.sigil = s.clone();
        }
        Some(opts)
    }
}

/// What `--emit` asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
enum EmitSpec {
    Format(EmitFormat),
    Tile(String),
}

fn parse_emit_spec(s: &str) -> Result<EmitSpec, String> {
    if let Some(name) = s.strip_prefix("tile:") {
        if name.is_empty() {
            return Err("`--emit tile:<name>` needs a tile name".to_string());
        }
        return Ok(EmitSpec::Tile(name.to_string()));
    }
    EmitFormat::parse(s)
        .filter(|f| *f != EmitFormat::Text)
        .map(EmitSpec::Format)
        .ok_or_else(|| {
            format!("unknown emit format '{s}'; use map, csv, jsonl (or json), or tile:<name>")
        })
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    compile: CompileArgs,
    /// Extern or input assignments as bare `name=value` arguments.
    #[arg(value_name = "NAME=VALUE")]
    assignments: Vec<String>,
    /// Number of cycles to run.
    #[arg(long, default_value_t = 10)]
    cycles: u64,
    /// First cycle value.
    #[arg(long, default_value_t = 0)]
    start: u64,
    /// Concurrent fibers, each with its own state over the shared
    /// program. A comma-separated list (`1,2,4,8`) runs a sweep: the
    /// program once per count, each run its own `--cycles`, and a table
    /// of throughput per count, in the `--report` format. A sweep
    /// measures, so it takes no `--emit`.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    fibers: Vec<usize>,
    /// Bind each fiber to a CPU of a physical core of its own, never two
    /// on the hardware threads of one core while a core has none, in
    /// the order of the CPUs the process may run on. Linux reads the
    /// cores from `/sys/devices/system/cpu`; elsewhere this places
    /// nothing. A sweep does not pin unless asked.
    #[arg(long)]
    pin: bool,
    /// Cycles per work unit claimed by a fiber.
    #[arg(long, default_value_t = 1024)]
    chunk: u64,
    /// Emit rows as they complete rather than in cycle order.
    #[arg(long)]
    unordered: bool,
    /// Emit the selected outputs each cycle: `map`, `csv`, `jsonl` (or
    /// `json`), or `tile:<name>` to emit one tile's rendered text per
    /// cycle. Every cycle emits one row, also when no selected value
    /// changed since the cycle before, as when every output is a
    /// constant, and when a value is not there: `jsonl` writes `null`,
    /// `csv` an empty field (an empty string is `""`), and `map` leaves
    /// the pair out.
    #[arg(long, value_name = "FORMAT", value_parser = parse_emit_spec)]
    emit: Option<EmitSpec>,
    /// Comma-separated outputs `--emit` writes, or a run without it
    /// pulls each cycle. Defaults to every declared output. A record's
    /// name selects each of its members, `p` the outputs `p.…`.
    #[arg(long = "emit-outputs", value_name = "NAMES")]
    emit_outputs: Option<String>,
    /// Write emitted rows here instead of stdout.
    #[arg(long, value_name = "PATH")]
    out: Option<PathBuf>,
    /// Set an extern or input slot: `--set name=value`. Same as a bare
    /// `name=value` argument. Repeatable.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    sets: Vec<String>,
    /// Feed the input stream NAME (`extern NAME: stream(T, …)`) from
    /// FILE as the run proceeds: one element per line, or for a stream
    /// of records one record per line, its members' values in the
    /// order the record type declares them, separated by commas or
    /// spaces. Blank lines and lines that begin with `#` are skipped.
    /// Before each cycle's pull the run appends the next
    /// `--append-per-cycle` elements of each file, one write per
    /// stream, in the order given. Repeatable; one fiber.
    #[arg(long = "append", value_name = "NAME=FILE")]
    appends: Vec<String>,
    /// How many elements of each `--append` file a cycle appends.
    #[arg(long = "append-per-cycle", value_name = "N", default_value_t = 1)]
    append_per_cycle: usize,
    /// Close the open segment of the product stream NAME (the binding
    /// of a `fold` with `split:`) after every K-th cycle's appends,
    /// before that cycle's pull. Repeatable.
    #[arg(long = "close", value_name = "NAME=K")]
    closes: Vec<String>,
    /// End every input stream (`Kernel::end_streams`) at the first
    /// cycle after every `--append` file is spent, before that cycle's
    /// pull: every open segment that holds an element closes as its
    /// last product, and the rows from then on read the ended streams.
    #[arg(long = "end-streams")]
    end_streams: bool,
    /// When a cursor's `over` spec yields several partitions, run this one.
    /// Without it, a run with as many fibers as partitions gives each
    /// fiber its own partition and every fiber walks the full cycle range.
    #[arg(long, value_name = "INDEX")]
    partition: Option<usize>,
    /// Cycles to run before timing starts.
    #[arg(long, default_value_t = 0)]
    warmup: u64,
    /// Report timing after the run, in the `--report` format.
    #[arg(long)]
    timing: bool,
    /// Print program statistics after compiling, in the `--report`
    /// format.
    #[arg(long)]
    stats: bool,
    /// The format of the reports `--timing` and `--stats` print: text or
    /// JSON, as `check --report` takes it.
    #[arg(long, value_enum, value_name = "FORMAT", default_value_t = Report::Text)]
    report: Report,
    /// Print the compiler event log after compiling.
    #[arg(long)]
    events: bool,
    /// Suppress compiler and runtime audit messages.
    #[arg(long, short)]
    quiet: bool,
}

#[derive(Args)]
struct CheckArgs {
    #[command(flatten)]
    compile: CompileArgs,
    /// Print program statistics.
    #[arg(long)]
    stats: bool,
    /// Print the compiler event log.
    #[arg(long)]
    events: bool,
    /// Print the output manifest.
    #[arg(long)]
    manifest: bool,
    /// Report as text or JSON, as `run --report` takes it.
    #[arg(long, value_enum, value_name = "FORMAT", default_value_t = Report::Text)]
    report: Report,
}

#[derive(Args)]
struct ExplainArgs {
    #[command(flatten)]
    compile: CompileArgs,
    /// Phases to narrate. Omit for every phase in order.
    #[arg(value_enum)]
    phases: Vec<Phase>,
}

#[derive(Args)]
struct VizArgs {
    #[command(flatten)]
    compile: CompileArgs,
    /// The rendering: DOT, Mermaid, or SVG.
    #[arg(long, value_enum, default_value_t = VizFormat::Dot)]
    format: VizFormat,
}

/// The engine a run drives.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Engine {
    /// The build's default engine: native code where the build has it,
    /// closures otherwise.
    Auto,
    /// The interpreter, with native cones per `--cones`.
    Interpreter,
    /// The closure tier: every node runs its generated closure.
    Closures,
    /// Native code where a node has a lowering, its closure elsewhere.
    Native,
    /// Native code and nothing else: a node with no native lowering
    /// runs through its kit, and a node with neither refuses the
    /// program, which is how you find out whether a program is fully
    /// native.
    PureNative,
}

/// How much of a compiled engine's work is skipped when inputs repeat.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum ProvenanceArg {
    /// The selector's choice from the graph's shape.
    Auto,
    /// Every evaluation runs every step.
    Raw,
    /// A changed input reruns only the steps downstream of it.
    Push,
    /// An output whose cone no changed input reaches is not recomputed.
    Pull,
    /// Both: per-step skipping and the cone guard.
    PushPull,
}

/// How much of the interpreter's graph is fused into native cones.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Cones {
    /// Cones where the cost model says they pay.
    Auto,
    /// No native code: the differential baseline.
    Off,
    /// Every eligible node joins a cone.
    Force,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum Report {
    Text,
    Json,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum VizFormat {
    Dot,
    Mermaid,
    Svg,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq, Debug)]
enum Phase {
    Lex,
    Parse,
    Inputs,
    Modules,
    Wires,
    Types,
    Lifecycle,
    Constants,
    Fusion,
    Engines,
    Provenance,
    Outputs,
    Traversals,
    Tiles,
}

const ALL_PHASES: [Phase; 14] = [
    Phase::Lex,
    Phase::Parse,
    Phase::Inputs,
    Phase::Modules,
    Phase::Wires,
    Phase::Types,
    Phase::Lifecycle,
    Phase::Constants,
    Phase::Fusion,
    Phase::Engines,
    Phase::Provenance,
    Phase::Outputs,
    Phase::Traversals,
    Phase::Tiles,
];

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Run(args) => run(*args),
        Command::Check(args) => check(args),
        Command::Explain(args) => explain(args),
        Command::Viz(args) => viz(args),
        Command::Perf(args) => perf::perf(args),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Compilation shared by every command
// ---------------------------------------------------------------------------

/// Everything a compile produced: the kernel on the run engine, its
/// event log, and the audit lines the compiler wrote while it ran.
struct Compiled {
    /// The interpreter's program: what `explain` describes node by
    /// node, and where `--stats` reads the program's outputs, cursors
    /// and traversals. The run's own when the run engine is the
    /// interpreter; otherwise compiled by [`describe`] on demand, since
    /// a run needs nothing from it.
    program: Option<Arc<PolydatProgram>>,
    /// The kernel the compile built on the run engine. A run answers the
    /// program's shape, its `__emit` output and its cursors' partitions
    /// from it, and drives it as its first fiber or its traversal root,
    /// so a run creates a kernel only for each further fiber and for the
    /// warmup: a `const` that is not a compile constant is evaluated
    /// once per kernel the run uses. `None` once the run has taken it.
    kernel: Option<Box<dyn Kernel>>,
    /// The engine `--engine` named, which the activations open on too.
    engine: KernelEngine,
    /// The engine the kernel runs, as it reports it
    /// ([`Kernel::engine`]): `--engine` with the provenance mode the
    /// selector chose for `auto`.
    run_engine: KernelEngine,
    /// What that engine decided for the root: its native segments,
    /// closure steps, and interpreted nodes.
    run_plan: EnginePlan,
    /// How that engine placed the root: its regions, the nodes in each,
    /// and why a node is outside native code.
    run_regions: polydat::EngineRegions,
    /// The fold record the source's compiles share
    /// ([`CompileOptions::folds`]): a second compile of the same source,
    /// the interpreter's program [`describe`] builds, takes the
    /// compile-constant values from it, so a compile-constant side
    /// channel, a `log_warn` among them, fires once.
    folds: Arc<FoldRecord>,
    events: CompileEventLog,
    /// The warnings of the build, from the run compile's ledger
    /// ([`CompileLedger::build_warnings`]): a degenerate comprehension,
    /// such as a clause whose source is empty, and an integer fold that
    /// wraps. `check`, `run` and `viz` print them on stderr, `explain`
    /// under its warnings, and `--stats --report json` lists them.
    build_warnings: Vec<BuildWarning>,
    audit: Vec<(LogLevel, String)>,
    elapsed: Duration,
}

static AUDIT: Mutex<Vec<(LogLevel, String)>> = Mutex::new(Vec::new());
static AUDIT_ECHO: Mutex<bool> = Mutex::new(true);

fn install_audit(echo: bool) {
    *AUDIT_ECHO.lock().unwrap() = echo;
    audit::set_log_fn(|level, msg| {
        AUDIT.lock().unwrap().push((level, msg.to_string()));
        if *AUDIT_ECHO.lock().unwrap() && matches!(level, LogLevel::Warn | LogLevel::Error) {
            eprintln!("{level:?}: {msg}");
        }
    });
    // vectordata reports through `log`, and this binary has no logger
    // of its own, so the bridge joins its records to the audit lines.
    // A later call finds the bridge already installed.
    let _ = audit::LogBridge::install();
}

fn take_audit() -> Vec<(LogLevel, String)> {
    std::mem::take(&mut *AUDIT.lock().unwrap())
}

fn read_source(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// The outputs `names` of `kernel`, bound once so the run reads each by
/// its position in the binding, with no lookup per pull
/// (runtime_model.md §6).
fn bind_pulls<'k>(
    kernel: &'k mut dyn Kernel,
    names: &[String],
) -> polydat::kernel::Accessor<&'k mut dyn Kernel> {
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    polydat::kernel::Accessor::bind(kernel, &names).unwrap_or_else(|e| panic!("{e}"))
}

/// One cycle of the run: advance the coordinates, then pull each bound
/// output, each its own read, in the order bound.
fn run_cycle(pulls: &mut polydat::kernel::Accessor<&mut dyn Kernel>, coords: &[u64]) {
    drive_cycle(pulls.kernel(), coords);
    for position in 0..pulls.len() {
        pulls.pull_at(position);
    }
}

/// Advance the coordinates to `coords`, one value per coordinate input.
/// Only coordinate inputs move; an extern, including an input a
/// `name=value` argument fixed for this run, keeps the value it was
/// given. A program with no coordinate left still runs a cycle: nothing
/// moved, so nothing would re-evaluate, and the kernel is told to run
/// everything again so a timed cycle does the program's work. A row
/// does not depend on this: the emit binding is `volatile` and runs at
/// every pull.
fn drive_cycle(kernel: &mut dyn Kernel, coords: &[u64]) {
    if coords.is_empty() {
        kernel.invalidate_all();
    } else {
        kernel.put_coordinates(coords);
    }
}

fn parse_source(source: &str) -> Result<PolydatFile, String> {
    let tokens = polydat::dsl::lexer::lex(source)?;
    polydat::dsl::parser::parse(tokens)
}

/// Parse a program, reading tiles that name no delimiters of their own
/// under the host's, when `--tile-delims` supplied any.
fn parse_program(source: &str, args: &CompileArgs) -> Result<PolydatFile, String> {
    let tokens = polydat::dsl::lexer::lex(source)?;
    match args.flags.tile_defaults() {
        Some(defaults) => polydat::dsl::parser::parse_with_tile_defaults(tokens, &defaults),
        None => polydat::dsl::parser::parse(tokens),
    }
}

/// The options every command compiles under, on `engine`, sharing the
/// fold record `folds` with every other compile of the same source.
fn compile_options(
    args: &CompileArgs,
    engine: KernelEngine,
    folds: &Arc<FoldRecord>,
) -> CompileOptions {
    // Modules beside the program live in its directory, the current
    // one for a bare file name; the program's own file is not one of
    // them. A program run from the command line declares its own
    // inputs; an open one keeps its inferred type, the options' default.
    CompileOptions::default()
        .source_file(&args.file)
        .lib_paths(args.flags.libs.iter().cloned())
        .keep_outputs(args.flags.keep.iter().cloned())
        .strict(args.flags.strict)
        .context(args.file.display().to_string())
        .folds(folds.clone())
        .engine(engine)
}

/// Compile the program once, on the run engine. Unless `quiet`, every
/// standard-library module a module beside the program or under `--lib`
/// hid ([`ModuleShadow`](polydat::kernel::ModuleShadow)) is a warning on stderr, whether or not the
/// compile succeeds: the hidden module is often why it fails. When
/// `warnings` is set, so is every warning of the build
/// ([`BuildWarning`]) the compile recorded, one line each, `warning: `
/// and its text, whether or not the compile succeeds.
fn compile_ast(
    ast: &PolydatFile,
    source: &str,
    args: &CompileArgs,
    quiet: bool,
    warnings: bool,
) -> Result<Compiled, String> {
    let engine = args.engines.one()?;
    let folds = FoldRecord::new();
    let ledger = CompileLedger::new();
    let options = compile_options(args, engine, &folds).ledger(ledger.clone());
    let mut events = CompileEventLog::new();
    take_audit();
    let start = Instant::now();
    let kernel = compile_ast_logged(ast, source, &options, &mut events);
    if !quiet {
        for shadow in ledger.module_shadows() {
            eprintln!("warning: {shadow}");
        }
    }
    let build_warnings = ledger.build_warnings();
    if warnings {
        for warning in &build_warnings {
            eprintln!("warning: {warning}");
        }
    }
    let kernel = kernel.map_err(|e| e.to_string())?;
    let elapsed = start.elapsed();
    let run_plan = kernel.plan();
    let run_regions = kernel.regions();
    let run_engine = kernel.engine();
    let program = kernel.as_interpreter().map(|k| k.program().clone());
    Ok(Compiled {
        program,
        kernel: Some(kernel),
        engine,
        run_engine,
        run_plan,
        run_regions,
        folds,
        events,
        build_warnings,
        audit: take_audit(),
        elapsed,
    })
}

/// The interpreter's program, for the commands that describe a program
/// node by node: the run's own when the run engine is the interpreter,
/// else compiled now under `--cones` with the run's fold record, so a
/// compile-constant step is not run a second time. Its events and audit
/// lines replace the run engine's in `compiled`.
fn describe(
    ast: &PolydatFile,
    source: &str,
    args: &CompileArgs,
    compiled: &mut Compiled,
) -> Result<Arc<PolydatProgram>, String> {
    if let Some(program) = &compiled.program {
        return Ok(program.clone());
    }
    let options = compile_options(
        args,
        KernelEngine::Interpreter(args.engines.cones()),
        &compiled.folds,
    );
    let mut events = CompileEventLog::new();
    take_audit();
    let kernel =
        compile_ast_logged(ast, source, &options, &mut events).map_err(|e| e.to_string())?;
    let program = kernel
        .as_interpreter()
        .map(|k| k.program().clone())
        .expect("the interpreter's program");
    compiled.events = events;
    compiled.audit = take_audit();
    compiled.program = Some(program.clone());
    Ok(program)
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------

fn run(args: RunArgs) -> Result<(), String> {
    match args.fibers.as_slice() {
        [] | [_] => {
            let fibers = args.fibers.first().copied().unwrap_or(1).max(1);
            let timed = run_at(&args, fibers, true)?;
            if args.timing {
                print_timing(args.report, &timed);
            }
            Ok(())
        }
        counts => {
            if args.emit.is_some() || args.out.is_some() {
                return Err(format!(
                    "--fibers {} runs a sweep, which measures throughput and writes no rows; \
                     give one fiber count to --emit",
                    counts
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                ));
            }
            let mut sweep = Vec::with_capacity(counts.len());
            for (i, &fibers) in counts.iter().enumerate() {
                sweep.push(run_at(&args, fibers.max(1), i == 0)?);
            }
            print_sweep(args.report, &sweep);
            Ok(())
        }
    }
}

/// What one run measured: the compile that built it, and the cycles its
/// fibers ran in the wall time, with each fiber's busy time.
struct Timed {
    compile: Duration,
    engine: KernelEngine,
    plan: EnginePlan,
    cycles: u64,
    fibers: usize,
    wall: Duration,
    busy: Vec<Duration>,
    /// The CPU each fiber was bound to under `--pin`, by fiber; empty
    /// for a run that placed none.
    pinned: Vec<usize>,
}

/// Where a run of `fibers` fibers binds them: under `--pin`, a physical
/// core each ([`placement::Placement`]); `None` without it, and where
/// the system places nothing, which a run not `--quiet` says.
fn placement_of(args: &RunArgs, fibers: usize) -> Option<placement::Placement> {
    if !args.pin {
        return None;
    }
    let placed = placement::Placement::of(fibers);
    if placed.is_none() && !args.quiet {
        eprintln!("--pin: this system places no fiber; the fibers run where it puts them");
    }
    placed
}

impl Timed {
    /// The run's figures: cycles per second, then wall and busy time
    /// per cycle in nanoseconds.
    fn rates(&self) -> (f64, f64, f64) {
        let per = |d: Duration| {
            if self.cycles > 0 {
                d.as_nanos() as f64 / self.cycles as f64
            } else {
                0.0
            }
        };
        let secs = self.wall.as_secs_f64();
        let rate = if secs > 0.0 {
            self.cycles as f64 / secs
        } else {
            0.0
        };
        (rate, per(self.wall), per(self.busy.iter().sum()))
    }
}

/// Compile the program and run it on `fibers` fibers. `reports` is
/// whether this run prints `--stats` and `--events`, which a sweep
/// prints for its first run only.
fn run_at(args: &RunArgs, fibers: usize, reports: bool) -> Result<Timed, String> {
    install_audit(!args.quiet);
    let source = read_source(&args.compile.file)?;

    // Assignments are a program transform: each `name=value` rewrites the
    // extern or input declaration, and the program's typing fuses the
    // text to the declared type. Nothing is set on states at runtime.
    let assignments: Vec<(String, String)> = args
        .assignments
        .iter()
        .chain(args.sets.iter())
        .map(|a| parse_assignment(a))
        .collect::<Result<_, _>>()?;
    let mut ast = parse_program(&source, &args.compile)?;
    assign_values(&mut ast, &assignments)?;

    // What the program declares, read from its source. The emit
    // transform needs the names before the program is compiled.
    // `declared_wires` reads them from the AST, so no probe compile
    // adds to the run's reported compile time, and the suite checks
    // it against what the compiler resolves.
    let declared = declared_wires(&ast);
    let traversal_mode = !declared.traversal_bodies.is_empty();
    // A record's name the scope does not bind as one output selects its
    // members, `p` the outputs `p.…`, in the order the scope binds them.
    let scope_names = |root: bool| -> Vec<&String> {
        if root {
            declared.root.names.iter().collect()
        } else {
            declared
                .traversal_bodies
                .iter()
                .flat_map(|b| &b.names)
                .collect()
        }
    };
    let selected: Vec<String> = match &args.emit_outputs {
        Some(list) => {
            let names = scope_names(!traversal_mode);
            let mut selected: Vec<String> = Vec::new();
            for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let prefix = format!("{name}.");
                let mut members: Vec<String> = Vec::new();
                if !names.iter().any(|n| *n == name) {
                    for n in names.iter().filter(|n| n.starts_with(&prefix)) {
                        if !members.contains(n) {
                            members.push((*n).clone());
                        }
                    }
                }
                if members.is_empty() {
                    selected.push(name.to_string());
                } else {
                    selected.extend(members);
                }
            }
            selected
        }
        // `--keep` keeps the outputs it names and drops the rest, so a
        // run selects the kept ones (a record's name keeps each of its
        // members), never one the compile dropped.
        None if !args.compile.flags.keep.is_empty() => declared
            .root
            .names
            .iter()
            .filter(|n| {
                args.compile.flags.keep.iter().any(|k| {
                    *n == k
                        || n.strip_prefix(k.as_str())
                            .is_some_and(|m| m.starts_with('.'))
                })
            })
            .cloned()
            .collect(),
        None => declared.root.names.clone(),
    };
    // Selected outputs must exist where they will be pulled: in every
    // traversal body when the program traverses, else at the root.
    if !traversal_mode {
        for name in &selected {
            if !declared.root.binds(name) && !declared.inputs.iter().any(|i| i == name) {
                return Err(format!(
                    "no output named '{name}'; declared outputs: {}",
                    declared.root.names.join(", ")
                ));
            }
        }
    } else if args.emit_outputs.is_some() {
        for (i, body) in declared.traversal_bodies.iter().enumerate() {
            for name in &selected {
                if !body.binds(name) {
                    return Err(format!(
                        "no output named '{name}' in the body of traversal {}; its outputs: {}",
                        i + 1,
                        body.names.join(", ")
                    ));
                }
            }
        }
    }

    // The emit transform: one appended binding that names the selected
    // wires. Everything else about emission is the node's business.
    // The binding is `volatile`, so it runs at every read that reaches
    // it and is never folded at build: each cycle's one pull of
    // `__emit` emits one row on every engine, whether the row's values
    // are per-cycle, depend only on an extern, or are all constants. A
    // plain binding emits only when it is not current, which for a row
    // of unchanging values is not once per cycle.
    // A program with top-level traversals runs in traversal mode: the
    // emit transform goes inside each for body, where it sees the
    // body's scope, and the run activates the traversals.

    // `--emit tile:<name>` selects the tile and the text format: the
    // tile's rendered text is the row. The tile lives where the emit
    // binding will: in every traversal body, else at the root.
    let (emit_format, selected) = match &args.emit {
        Some(EmitSpec::Tile(name)) => {
            let present = if traversal_mode {
                declared.traversal_bodies.iter().all(|b| b.binds(name))
            } else {
                declared.root.binds(name)
            };
            if !present {
                let known: Vec<String> = if traversal_mode {
                    declared
                        .traversal_bodies
                        .iter()
                        .flat_map(|b| b.names.clone())
                        .collect()
                } else {
                    declared.root.names.clone()
                };
                return Err(format!(
                    "no tile or output named '{name}'; declared outputs: {}",
                    known.join(", ")
                ));
            }
            (Some(EmitFormat::Text), vec![name.clone()])
        }
        Some(EmitSpec::Format(f)) => (Some(*f), selected),
        None => (None, selected),
    };

    let emit_binding = |names: &[String]| -> Result<Statement, String> {
        let fmt_name = match emit_format {
            Some(EmitFormat::Map) => "map",
            Some(EmitFormat::Csv) => "csv",
            Some(EmitFormat::Jsonl) => "jsonl",
            Some(EmitFormat::Text) => "text",
            None => unreachable!(),
        };
        // Each value is an argument after the names, so a row of no
        // values is the call with the format and the names alone.
        let values: String = names.iter().map(|n| format!(", {n}")).collect();
        let binding = format!(
            "volatile __emit := emit_row(\"{fmt_name}\", \"{}\"{values})\n",
            names.join(","),
        );
        // The binding is the CLI's, not the program's: a kernel reads it
        // by name and does not list it among the program's outputs.
        let mut emit_ast = parse_source(&binding)?;
        let mut statement = emit_ast.statements.remove(0);
        if let Statement::Binding(b) = &mut statement {
            b.author = polydat::dsl::ast::BindingAuthor::Tool;
        }
        Ok(statement)
    };

    // One compile, of the program that runs. The emit transform is
    // applied to the AST first when there is one.
    if emit_format.is_some() {
        if traversal_mode {
            let mut bodies = declared.traversal_bodies.iter();
            for stmt in ast.statements.iter_mut() {
                if let Statement::For(f) = stmt {
                    let wires = bodies.next();
                    let explicit =
                        args.emit_outputs.is_some() || matches!(args.emit, Some(EmitSpec::Tile(_)));
                    let names: Vec<String> = if explicit {
                        selected.clone()
                    } else {
                        body_output_names(&f.body, wires)
                    };
                    f.body.push(emit_binding(&names)?);
                }
            }
        } else {
            ast.statements.push(emit_binding(&selected)?);
        }
    }
    let quiet = args.quiet || !reports;
    let mut compiled = compile_ast(&ast, &source, &args.compile, quiet, !quiet)?;

    if reports && args.events {
        print!("{}", compiled.events.format());
    }
    if reports && args.stats {
        let program = describe(&ast, &source, &args.compile, &mut compiled)?;
        print_stats(&program, &compiled, args.report);
    }

    let feeds_streams = !args.appends.is_empty() || !args.closes.is_empty() || args.end_streams;
    if feeds_streams && (traversal_mode || fibers > 1) {
        return Err(
            "--append, --close and --end-streams write the streams of one kernel: a run of one \
             fiber over a program with no top-level `for`"
                .into(),
        );
    }
    if traversal_mode {
        return run_traversals(args, fibers, &mut compiled, emit_format, &selected);
    }
    // The kernel the compile built: the shape, the `__emit` output and
    // the cursors are read from it, and it runs as the first fiber.
    let mut first = compiled.kernel.take().expect("the compile's kernel");
    // The streams the run feeds, which the first fiber writes before
    // each cycle's pull.
    let mut feed = feed::StreamFeed::plan(
        first.as_ref(),
        &args.appends,
        args.append_per_cycle,
        &args.closes,
        args.end_streams,
    )?;
    let feed_error: Mutex<Option<String>> = Mutex::new(None);

    // Cursor narrowing. Each cursor declared `over <spec>` resolves to a
    // list of partitions; this run either represents one of them or, when
    // fibers and partitions match, spreads them one per fiber.
    let mut plan = CursorPlan {
        per_cursor: Vec::new(),
        per_fiber: false,
    };
    {
        for schema in first.cursor_schemas().to_vec() {
            let parts = cursor_over_partitions_on(first.as_mut(), &schema)?;
            if parts.is_empty() {
                continue;
            }
            let chosen: Vec<Partition> = match (parts.len(), args.partition) {
                (1, _) => vec![parts[0]],
                (_, Some(i)) => vec![*parts.get(i).ok_or_else(|| {
                    format!(
                        "cursor '{}' resolves to {} partitions; --partition {i} is out of range",
                        schema.name,
                        parts.len()
                    )
                })?],
                (n, None) if n == fibers => {
                    plan.per_fiber = true;
                    parts.clone()
                }
                (n, None) => {
                    return Err(format!(
                        "cursor '{}' resolves to {n} partitions; pass --partition INDEX to run one, or --fibers {n} to run one per fiber",
                        schema.name
                    ));
                }
            };
            plan.per_cursor.push((schema.name.clone(), chosen));
        }
        emit::take_rows();
    }
    if !args.quiet {
        for (name, parts) in &plan.per_cursor {
            for p in parts {
                eprintln!(
                    "cursor {name}: partition {}/{} [{}, {})",
                    p.idx + 1,
                    p.count.max(1),
                    p.start_ord,
                    p.end_ord
                );
            }
        }
    }

    // Which outputs each cycle pulls. With emission, pulling `__emit`
    // pulls everything it names; without it, pull the selection.
    let pull_names: Vec<String> = if emit_format.is_some() {
        first
            .output("__emit")
            .map_err(|_| "emit transform did not produce __emit")?;
        vec!["__emit".to_string()]
    } else {
        selected.to_vec()
    };
    // The coordinates in their flat form, which `put_coordinates` takes: a
    // value for each `u64` coordinate and two for each register word.
    // Every one of them takes the cycle.
    let coord_slots = first.coord_slots();
    // The program each further kernel the run uses is created from: one
    // per fiber after the first, and the warmup's. A fork of the first
    // kernel, which is fresh, hands it over without evaluating a const.
    let program = (fibers > 1 || args.warmup > 0).then(|| first.fork().into_program());

    let chunk = args.chunk.max(1);
    let total = args.cycles;
    let start_cycle = args.start;

    // Output sink.
    let sink: Box<dyn Write + Send> = match &args.out {
        Some(path) => Box::new(std::io::BufWriter::new(
            std::fs::File::create(path)
                .map_err(|e| format!("cannot create {}: {e}", path.display()))?,
        )),
        None => Box::new(std::io::BufWriter::new(std::io::stdout())),
    };
    let sink = Arc::new(Mutex::new(sink));
    if let Some(fmt) = emit_format {
        let names: Vec<&str> = selected.iter().map(String::as_str).collect();
        if let Some(h) = emit::header(fmt, &names) {
            writeln!(sink.lock().unwrap(), "{h}").map_err(|e| e.to_string())?;
        }
    }

    // Warmup on one kernel, untimed.
    if let Some(program) = program.as_ref().filter(|_| args.warmup > 0) {
        let mut kernel = program.clone().create_kernel();
        plan.apply(kernel.as_mut(), 0)?;
        let mut pulls = bind_pulls(kernel.as_mut(), &pull_names);
        let mut coords = vec![0u64; coord_slots];
        for c in 0..args.warmup {
            coords.fill(start_cycle.wrapping_add(c));
            run_cycle(&mut pulls, &coords);
        }
        emit::take_rows();
    }

    // The run. Fibers claim chunks from a shared counter; each chunk's
    // rows travel with a sequence number so the writer can restore
    // cycle order when asked to.
    let next_chunk = AtomicU64::new(0);
    let chunk_count = total.div_ceil(chunk);
    let per_fiber = plan.per_fiber;
    let (tx, rx) = mpsc::channel::<(u64, Vec<String>)>();
    let fiber_busy: Mutex<Vec<Duration>> = Mutex::new(vec![Duration::ZERO; fibers]);
    let placement = placement_of(args, fibers);
    let run_start = Instant::now();

    let mut first = Some(first);
    std::thread::scope(|s| {
        for fiber in 0..fibers {
            let mut kernel = match first.take() {
                Some(kernel) => kernel,
                None => program
                    .clone()
                    .expect("a program for every fiber after the first")
                    .create_kernel(),
            };
            let tx = tx.clone();
            let pull_names = &pull_names;
            let next_chunk = &next_chunk;
            let fiber_busy = &fiber_busy;
            let emitting = emit_format.is_some();
            let plan = &plan;
            let placement = &placement;
            let mut feed = feed.take();
            let feed_error = &feed_error;
            s.spawn(move || {
                if let Some(placement) = placement {
                    placement.pin(fiber);
                }
                plan.apply(kernel.as_mut(), fiber)
                    .expect("the plan names cursors the program declares");
                // The outputs bound once per fiber: no lookup per pull.
                let mut pulls = bind_pulls(kernel.as_mut(), pull_names);
                let mut coords = vec![0u64; coord_slots];
                let mut busy = Duration::ZERO;
                // Shared mode: fibers claim chunks of one cycle range.
                // Per-fiber mode: every fiber walks the whole range over
                // its own partition, and its rows sort after the
                // previous fiber's.
                let mut local = 0u64;
                'chunks: loop {
                    let local_seq = if per_fiber {
                        let s = local;
                        local += 1;
                        s
                    } else {
                        next_chunk.fetch_add(1, Ordering::Relaxed)
                    };
                    if local_seq >= chunk_count {
                        break;
                    }
                    let seq = if per_fiber {
                        fiber as u64 * chunk_count + local_seq
                    } else {
                        local_seq
                    };
                    let lo = start_cycle.wrapping_add(local_seq * chunk);
                    let n = chunk.min(total - local_seq * chunk);
                    let t = Instant::now();
                    for i in 0..n {
                        if let Some(feed) = feed.as_mut()
                            && let Err(e) = feed.before_cycle(pulls.kernel(), local_seq * chunk + i)
                        {
                            *feed_error.lock().unwrap() = Some(e);
                            break 'chunks;
                        }
                        coords.fill(lo.wrapping_add(i));
                        run_cycle(&mut pulls, &coords);
                    }
                    busy += t.elapsed();
                    if emitting {
                        let rows = emit::take_rows();
                        let _ = tx.send((seq, rows));
                    }
                }
                fiber_busy.lock().unwrap()[fiber] = busy;
            });
        }
        drop(tx);

        // Writer on the main thread.
        let mut out = sink.lock().unwrap();
        if args.unordered {
            for (_, rows) in rx {
                for r in rows {
                    let _ = writeln!(out, "{r}");
                }
            }
        } else {
            let mut expected = 0u64;
            let mut pending: BTreeMap<u64, Vec<String>> = BTreeMap::new();
            for (seq, rows) in rx {
                pending.insert(seq, rows);
                while let Some(rows) = pending.remove(&expected) {
                    for r in rows {
                        let _ = writeln!(out, "{r}");
                    }
                    expected += 1;
                }
            }
        }
        let _ = out.flush();
    });
    let wall = run_start.elapsed();
    if let Some(e) = feed_error.into_inner().unwrap() {
        return Err(e);
    }

    Ok(Timed {
        compile: compiled.elapsed,
        engine: compiled.run_engine,
        plan: compiled.run_plan,
        cycles: if per_fiber {
            total * fibers as u64
        } else {
            total
        },
        fibers,
        wall,
        busy: fiber_busy.into_inner().unwrap(),
        pinned: placement.map(|p| p.cpus().to_vec()).unwrap_or_default(),
    })
}

/// Which partition each cursor takes, per fiber.
struct CursorPlan {
    /// Cursor name and its chosen partitions. One entry means every
    /// fiber shares it; `fibers` entries means fiber `i` takes entry `i`.
    per_cursor: Vec<(String, Vec<Partition>)>,
    per_fiber: bool,
}

impl CursorPlan {
    fn apply(&self, kernel: &mut dyn Kernel, fiber: usize) -> Result<(), String> {
        for (name, parts) in &self.per_cursor {
            let p = if parts.len() == 1 {
                &parts[0]
            } else {
                &parts[fiber.min(parts.len() - 1)]
            };
            kernel.set_cursor(name, p).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Wires a compiled body computes itself: its outputs that are not its
/// inputs (elements, cascade, cycle) and not compiler-internal.
fn body_wire_names(program: &PolydatProgram) -> Vec<String> {
    program
        .own_output_names()
        .into_iter()
        .filter(|n| !n.starts_with("__") && program.find_input(n).is_none())
        .map(str::to_string)
        .collect()
}

/// The outputs a for body's bindings and tiles declare, excluding
/// compiler-internal names, in the body's order: each target, each tile
/// by its name, or each member of a record target by its dotted name, as
/// `wires` (the body's
/// [`declared_wires`](polydat::dsl::transform::declared_wires)) lists it.
fn body_output_names(
    body: &[Statement],
    wires: Option<&polydat::dsl::transform::ScopeWires>,
) -> Vec<String> {
    let targets: Vec<&str> = body
        .iter()
        .flat_map(|stmt| match stmt {
            Statement::Binding(b) => b.targets.iter().map(String::as_str).collect(),
            Statement::Tile(t) => vec![t.name.as_str()],
            _ => Vec::new(),
        })
        .filter(|t| !t.starts_with("__"))
        .collect();
    let Some(wires) = wires else {
        return targets.into_iter().map(str::to_string).collect();
    };
    wires
        .names
        .iter()
        .filter(|name| {
            let root = name.split('.').next().unwrap_or(name);
            targets.contains(&root)
        })
        .cloned()
        .collect()
}

/// Run every top-level traversal of the program (for_traversal.md
/// §3.6). Fibers take activations by index, stride `fibers`, so no
/// coordination is needed. Each activation runs its cycles under the
/// for_traversal.md §3.4 rule, capped
/// by `--cycles`. Rows are ordered by traversal and activation index
/// unless `--unordered` is given.
fn run_traversals(
    args: &RunArgs,
    fibers: usize,
    compiled: &mut Compiled,
    emit_format: Option<EmitFormat>,
    selected: &[String],
) -> Result<Timed, String> {
    let cap = args.cycles.max(1);

    let sink: Box<dyn Write + Send> = match &args.out {
        Some(path) => Box::new(std::io::BufWriter::new(
            std::fs::File::create(path)
                .map_err(|e| format!("cannot create {}: {e}", path.display()))?,
        )),
        None => Box::new(std::io::BufWriter::new(std::io::stdout())),
    };
    let sink = Arc::new(Mutex::new(sink));

    // Open every traversal against the kernel the compile built, on the
    // run engine, positioned at --start.
    let mut root = compiled.kernel.take().expect("the compile's kernel");
    // `--start` positions the first coordinate, when the root has one.
    let start = [args.start];
    root.put_coordinates(&start[..root.coord_slots().min(1)]);
    let streams = root.traverse_all()?;
    if !args.quiet {
        for (i, s) in streams.iter().enumerate() {
            eprintln!(
                "traversal {i}: for {}  ({} activations)",
                s.traversal().source_text,
                s.len()
            );
        }
    }
    // Header rows travel with each traversal's first activation, so a
    // format with a header (csv) labels each traversal's columns even
    // when the bodies differ.
    let headers: Vec<Option<String>> = streams
        .iter()
        .map(|s| {
            let fmt = emit_format?;
            let names: Vec<String> = if args.emit_outputs.is_some() {
                selected.to_vec()
            } else {
                body_wire_names(&s.traversal().program)
            };
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            emit::header(fmt, &refs)
        })
        .collect();

    // Sequence numbers: activation index within a traversal, offset by
    // the activations of the traversals before it.
    let offsets: Vec<u64> = streams
        .iter()
        .scan(0u64, |acc, s| {
            let o = *acc;
            *acc += s.len() as u64;
            Some(o)
        })
        .collect();
    let total_activations: u64 = streams.iter().map(|s| s.len() as u64).sum();

    let (tx, rx) = mpsc::channel::<(u64, Vec<String>)>();
    let cycles_run = AtomicU64::new(0);
    let fiber_busy: Mutex<Vec<Duration>> = Mutex::new(vec![Duration::ZERO; fibers]);
    let placement = placement_of(args, fibers);
    let run_start = Instant::now();
    let engine = compiled.engine;

    std::thread::scope(|s| {
        for fiber in 0..fibers {
            let tx = tx.clone();
            let streams = &streams;
            let offsets = &offsets;
            let headers = &headers;
            let cycles_run = &cycles_run;
            let fiber_busy = &fiber_busy;
            let emitting = emit_format.is_some();
            let placement = &placement;
            s.spawn(move || {
                if let Some(placement) = placement {
                    placement.pin(fiber);
                }
                let mut busy = Duration::ZERO;
                for (t, stream) in streams.iter().enumerate() {
                    let pull_names: Vec<String> = if emitting {
                        vec!["__emit".to_string()]
                    } else if args.emit_outputs.is_some() {
                        selected.to_vec()
                    } else {
                        body_wire_names(&stream.traversal().program)
                    };
                    let mut i = fiber;
                    while i < stream.len() {
                        let start = Instant::now();
                        // Every activation runs on the run engine.
                        let activation: Result<Box<dyn CycleKernel>, String> = stream
                            .activation_on(i, engine)
                            .map(|act| Box::new(act) as Box<dyn CycleKernel>)
                            .map_err(|e| e.to_string());
                        let rows = match activation {
                            Ok(mut act) => {
                                let n = act.count().min(cap);
                                let mut rows = Vec::new();
                                if i == 0
                                    && let Some(h) = &headers[t]
                                {
                                    rows.push(h.clone());
                                }
                                for c in 0..n {
                                    let kernel = act.at(c);
                                    if emitting {
                                        kernel.pull("__emit");
                                    } else {
                                        let line: Vec<String> = pull_names
                                            .iter()
                                            .map(|name| {
                                                let value = kernel.pull(name);
                                                format!(
                                                    "{name}={}",
                                                    display_as(&value, kernel.output_type(name))
                                                )
                                            })
                                            .collect();
                                        rows.push(format!("{t}/{i}/{c} {}", line.join(" ")));
                                    }
                                }
                                cycles_run.fetch_add(n, Ordering::Relaxed);
                                if emitting {
                                    rows.extend(emit::take_rows());
                                }
                                rows
                            }
                            Err(e) => vec![format!("error: activation {i} of traversal {t}: {e}")],
                        };
                        busy += start.elapsed();
                        let _ = tx.send((offsets[t] + i as u64, rows));
                        i += fibers;
                    }
                }
                fiber_busy.lock().unwrap()[fiber] = busy;
            });
        }
        drop(tx);

        let mut out = sink.lock().unwrap();
        if args.unordered {
            for (_, rows) in rx {
                for r in rows {
                    let _ = writeln!(out, "{r}");
                }
            }
        } else {
            let mut expected = 0u64;
            let mut pending: BTreeMap<u64, Vec<String>> = BTreeMap::new();
            for (seq, rows) in rx {
                pending.insert(seq, rows);
                while let Some(rows) = pending.remove(&expected) {
                    for r in rows {
                        let _ = writeln!(out, "{r}");
                    }
                    expected += 1;
                }
            }
        }
        let _ = out.flush();
    });
    let wall = run_start.elapsed();

    if args.timing && !args.quiet {
        eprintln!(
            "{total_activations} activations across {} traversal(s)",
            streams.len()
        );
    }
    Ok(Timed {
        compile: compiled.elapsed,
        engine: compiled.run_engine,
        plan: compiled.run_plan,
        cycles: cycles_run.load(Ordering::Relaxed),
        fibers,
        wall,
        busy: fiber_busy.into_inner().unwrap(),
        pinned: placement.map(|p| p.cpus().to_vec()).unwrap_or_default(),
    })
}

/// The engine's plan as the JSON reports write it.
fn plan_json(plan: &EnginePlan) -> serde_json::Value {
    serde_json::json!({
        "native_segments": plan.native_segments,
        "closure_steps": plan.closure_steps,
        "interpreted_nodes": plan.interpreted_nodes,
    })
}

/// One run's figures as the JSON reports write them.
fn run_json(t: &Timed) -> serde_json::Map<String, serde_json::Value> {
    let (rate, per_cycle_ns, fiber_ns) = t.rates();
    let mut obj = serde_json::Map::new();
    obj.insert("cycles".into(), t.cycles.into());
    obj.insert("fibers".into(), t.fibers.into());
    obj.insert("wall_ns".into(), (t.wall.as_nanos() as u64).into());
    obj.insert("cycles_per_second".into(), rate.into());
    obj.insert("wall_ns_per_cycle".into(), per_cycle_ns.into());
    obj.insert("fiber_ns_per_cycle".into(), fiber_ns.into());
    obj.insert(
        "fiber_busy_ns".into(),
        t.busy
            .iter()
            .map(|b| b.as_nanos() as u64)
            .collect::<Vec<_>>()
            .into(),
    );
    obj.insert("pinned_cpus".into(), t.pinned.clone().into());
    obj
}

/// The text line naming the CPUs a run bound its fibers to, by fiber;
/// `None` for a run that placed none.
fn pinned_line(t: &Timed) -> Option<String> {
    (!t.pinned.is_empty()).then(|| {
        let cpus: Vec<String> = t.pinned.iter().map(usize::to_string).collect();
        format!(
            "pinned       cpus {} (fiber by fiber, a physical core each while the cores last)",
            cpus.join(",")
        )
    })
}

/// `--timing`: one run's report.
fn print_timing(report: Report, t: &Timed) {
    let (rate, per_cycle_ns, fiber_ns) = t.rates();
    match report {
        Report::Text => {
            println!();
            println!("compile      {:?}", t.compile);
            println!("engine       {}: {}", t.engine, t.plan);
            println!("cycles       {}", t.cycles);
            println!("fibers       {}", t.fibers);
            if let Some(line) = pinned_line(t) {
                println!("{line}");
            }
            println!("wall         {:?}", t.wall);
            println!("throughput   {:.3} M cycles/s", rate / 1e6);
            println!("wall/cycle   {per_cycle_ns:.1} ns");
            println!("fiber/cycle  {fiber_ns:.1} ns  (busy time summed over fibers, per cycle)");
            for (i, b) in t.busy.iter().enumerate() {
                println!("  fiber {i:<3} busy {b:?}");
            }
        }
        Report::Json => {
            let mut obj = serde_json::Map::new();
            obj.insert("compile_ns".into(), (t.compile.as_nanos() as u64).into());
            obj.insert("engine".into(), t.engine.to_string().into());
            obj.insert("plan".into(), plan_json(&t.plan));
            obj.extend(run_json(t));
            println!("{}", serde_json::Value::Object(obj));
        }
    }
}

/// `--fibers` with several counts: a row per run, its throughput, its
/// time per cycle, and its throughput over the first run's.
fn print_sweep(report: Report, sweep: &[Timed]) {
    let Some(first) = sweep.first() else {
        return;
    };
    let base = first.rates().0;
    let speedup = |rate: f64| if base > 0.0 { rate / base } else { 0.0 };
    match report {
        Report::Text => {
            println!();
            println!("engine       {}: {}", first.engine, first.plan);
            if let Some(line) = sweep.last().and_then(pinned_line) {
                println!("{line}");
            }
            println!(
                "{:>6} {:>12} {:>12} {:>13} {:>14} {:>8}",
                "fibers", "cycles", "M cycles/s", "wall/cycle", "fiber/cycle", "speedup"
            );
            for t in sweep {
                let (rate, per_cycle_ns, fiber_ns) = t.rates();
                println!(
                    "{:>6} {:>12} {:>12.3} {:>10.1} ns {:>11.1} ns {:>7.2}x",
                    t.fibers,
                    t.cycles,
                    rate / 1e6,
                    per_cycle_ns,
                    fiber_ns,
                    speedup(rate)
                );
            }
            println!(
                "\nspeedup is a run's throughput over the first run's; fiber/cycle is the busy \
                 time summed over the fibers, per cycle."
            );
        }
        Report::Json => {
            let runs: Vec<serde_json::Value> = sweep
                .iter()
                .map(|t| {
                    let mut run = run_json(t);
                    run.insert("compile_ns".into(), (t.compile.as_nanos() as u64).into());
                    run.insert("speedup".into(), speedup(t.rates().0).into());
                    serde_json::Value::Object(run)
                })
                .collect();
            let obj = serde_json::json!({
                "engine": first.engine.to_string(),
                "plan": plan_json(&first.plan),
                "sweep": runs,
            });
            println!("{obj}");
        }
    }
}

// ---------------------------------------------------------------------------
// check
// ---------------------------------------------------------------------------

fn check(args: CheckArgs) -> Result<(), String> {
    install_audit(true);
    let source = read_source(&args.compile.file)?;
    let ast = parse_program(&source, &args.compile)?;
    let mut compiled = compile_ast(&ast, &source, &args.compile, false, true)?;
    let program = describe(&ast, &source, &args.compile, &mut compiled)?;
    let program = &program;
    match args.report {
        Report::Text => {
            println!(
                "ok: {} nodes, {} wires, {} inputs, {} outputs, compiled in {:?}",
                program.node_count(),
                program.wire_count(),
                program.input_names().len(),
                program.output_count(),
                compiled.elapsed
            );
            if args.events {
                print!("{}", compiled.events.format());
            }
            if args.stats {
                print_stats(program, &compiled, Report::Text);
            }
            if args.manifest {
                for e in extract_manifest(program) {
                    println!(
                        "{:<24} {:?}{}",
                        e.name,
                        e.port_type,
                        modifier_suffix(&e.modifier)
                    );
                }
            }
        }
        Report::Json => {
            let mut obj = serde_json::Map::new();
            obj.insert("ok".into(), true.into());
            obj.insert(
                "compile_ns".into(),
                (compiled.elapsed.as_nanos() as u64).into(),
            );
            obj.insert("stats".into(), stats_json(program, &compiled));
            if args.manifest {
                let m: Vec<serde_json::Value> = extract_manifest(program)
                    .into_iter()
                    .map(|e| serde_json::json!({"name": e.name, "type": format!("{:?}", e.port_type), "const": e.modifier.has(WireModifier::Const), "shared": e.modifier.has(WireModifier::Shared)}))
                    .collect();
                obj.insert("manifest".into(), m.into());
            }
            if args.events {
                let ev: Vec<String> = compiled
                    .events
                    .events()
                    .iter()
                    .map(|e| format!("{e:?}"))
                    .collect();
                obj.insert("events".into(), ev.into());
            }
            println!("{}", serde_json::Value::Object(obj));
        }
    }
    Ok(())
}

fn modifier_suffix(m: &polydat::dsl::ast::BindingModifier) -> String {
    let mut parts = Vec::new();
    if m.has(WireModifier::Const) {
        parts.push("const");
    }
    if m.has(WireModifier::Shared) {
        parts.push("shared");
    }
    if m.has(WireModifier::Volatile) {
        parts.push("volatile");
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("  [{}]", parts.join(" "))
    }
}

/// The size of the program's graph: its nodes and its wires, counted
/// through the interpreter's cones, so the answer is the program's and
/// not a fact about how much of it one engine fused.
fn graph_size(program: &PolydatProgram) -> (usize, usize) {
    let (mut nodes, mut wires) = (0, 0);
    for i in 0..program.node_count() {
        match program.node_ref(i).fusion_subgraph() {
            Some(cone) => {
                nodes += cone.members.len();
                wires += cone.wiring.iter().map(Vec::len).sum::<usize>();
            }
            None => {
                nodes += 1;
                wires += program.node_wiring(i).len();
            }
        }
    }
    (nodes, wires)
}

/// Where the run engine placed the program's nodes: how many are in
/// native segments, in closure steps and interpreted, and, for the
/// nodes outside native code, how many have each reason, most first.
struct Placement {
    native: usize,
    closure: usize,
    interpreted: usize,
    not_native: Vec<(String, usize)>,
}

impl Placement {
    fn of(regions: &polydat::EngineRegions) -> Self {
        let mut placement = Placement {
            native: 0,
            closure: 0,
            interpreted: 0,
            not_native: Vec::new(),
        };
        let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
        for region in &regions.regions {
            let count = match region.kind {
                polydat::RegionKind::NativeSegment => &mut placement.native,
                polydat::RegionKind::ClosureStep => &mut placement.closure,
                _ => &mut placement.interpreted,
            };
            *count += region.nodes.len();
            for node in &region.nodes {
                if let Some(why) = &node.not_native {
                    *reasons.entry(why.to_string()).or_default() += 1;
                }
            }
        }
        placement.not_native = reasons.into_iter().collect();
        placement
            .not_native
            .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        placement
    }

    /// The non-zero counts: `6 node(s) in native segments, 1 node(s)
    /// interpreted`.
    fn summary(&self) -> String {
        let parts: Vec<String> = [
            (self.native, "in native segments"),
            (self.closure, "in closure steps"),
            (self.interpreted, "interpreted"),
        ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, place)| format!("{count} node(s) {place}"))
        .collect();
        if parts.is_empty() {
            "no nodes".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// Print a kernel's regions, one per line: its index, its kind, and
/// the nodes in it as `names = function`, each node outside a native
/// segment with the reason it is.
fn print_regions(regions: &polydat::EngineRegions) {
    for (index, region) in regions.regions.iter().enumerate() {
        let nodes: Vec<String> = region
            .nodes
            .iter()
            .map(|node| match &node.not_native {
                Some(why) => format!("{node}  ({why})"),
                None => node.to_string(),
            })
            .collect();
        println!(
            "  [{index:>3}] {:<17} {}",
            region.kind.to_string(),
            nodes.join("; ")
        );
    }
}

/// The program's statistics, as text or as the JSON `check --report
/// json` prints under `stats`.
fn print_stats(program: &PolydatProgram, compiled: &Compiled, report: Report) {
    if report == Report::Json {
        println!("{}", stats_json(program, compiled));
        return;
    }
    let (nodes, wires) = graph_size(program);
    let placement = Placement::of(&compiled.run_regions);
    println!();
    println!("nodes         {nodes}");
    println!("wires         {wires}");
    println!(
        "avg degree    {:.2}",
        if nodes == 0 {
            0.0
        } else {
            wires as f64 / nodes as f64
        }
    );
    println!("inputs        {}", program.input_names().len());
    println!(
        "outputs       {}  (const {}, shared {}, side-effect {})",
        program.output_count(),
        program.const_outputs().len(),
        program.shared_outputs().len(),
        program.outputs_with_side_effects().len()
    );
    println!(
        "run engine    {}: {}",
        compiled.run_engine, compiled.run_plan
    );
    println!("placement     {}", placement.summary());
    for (why, count) in &placement.not_native {
        println!("not native    {count} {why}");
    }
    println!("deterministic {}", program.is_deterministic());
    println!("cursors       {}", program.cursor_schemas().len());
    println!(
        "traversals    {} (producers {})",
        program.traversals().len(),
        program.producers().len()
    );
    println!(
        "programs      {} (root plus one per for body at every depth)",
        polydat::kernel::program_count(program)
    );
    println!(
        "events        {} recorded ({} warnings, {} advisories)",
        compiled.events.events().len(),
        compiled.events.warnings().len(),
        compiled.events.advisories().len()
    );
    println!("compile       {:?}", compiled.elapsed);
}

fn stats_json(program: &PolydatProgram, compiled: &Compiled) -> serde_json::Value {
    let (nodes, wires) = graph_size(program);
    let placement = Placement::of(&compiled.run_regions);
    let not_native: serde_json::Map<String, serde_json::Value> = placement
        .not_native
        .iter()
        .map(|(why, count)| (why.clone(), serde_json::json!(count)))
        .collect();
    serde_json::json!({
        "nodes": nodes,
        "wires": wires,
        "avg_degree": if nodes == 0 { 0.0 } else { wires as f64 / nodes as f64 },
        "inputs": program.input_names().len(),
        "outputs": program.output_count(),
        "const_outputs": program.const_outputs().len(),
        "shared_outputs": program.shared_outputs().len(),
        "side_effect_outputs": program.outputs_with_side_effects().len(),
        "placement": {
            "native_nodes": placement.native,
            "closure_nodes": placement.closure,
            "interpreted_nodes": placement.interpreted,
            "not_native": not_native,
        },
        "run_engine": compiled.run_engine.to_string(),
        "run_plan": {
            "native_segments": compiled.run_plan.native_segments,
            "closure_steps": compiled.run_plan.closure_steps,
            "interpreted_nodes": compiled.run_plan.interpreted_nodes,
        },
        "deterministic": program.is_deterministic(),
        "cursors": program.cursor_schemas().len(),
        "events": compiled.events.events().len(),
        "warnings": compiled.events.warnings().len(),
        "build_warnings": compiled
            .build_warnings
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
    })
}

// ---------------------------------------------------------------------------
// explain
// ---------------------------------------------------------------------------

fn explain(args: ExplainArgs) -> Result<(), String> {
    install_audit(false);
    let source = read_source(&args.compile.file)?;
    let phases: Vec<Phase> = if args.phases.is_empty() {
        ALL_PHASES.to_vec()
    } else {
        args.phases.clone()
    };

    // Lex and parse are narrated from their own results so a program
    // that fails later still explains its front end.
    let tokens = polydat::dsl::lexer::lex(&source)?;
    let ast = parse_program(&source, &args.compile)?;
    let mut compiled = compile_ast(&ast, &source, &args.compile, false, false)?;
    let program = describe(&ast, &source, &args.compile, &mut compiled)?;
    let program = &program;
    let events = compiled.events.events();

    let input_name = |idx: usize| program.input_name_by_idx(idx).unwrap_or("?").to_string();
    let wire_label = |w: &WireSource| match w {
        WireSource::Input(i) => format!("input {}", input_name(*i)),
        WireSource::NodeOutput(n, p) => {
            let meta = program.node_meta(*n);
            if meta.outs.len() > 1 {
                format!("{}.{}", meta.name, meta.outs[*p].name)
            } else {
                meta.name.clone()
            }
        }
    };

    for phase in phases {
        println!("== {} ==", phase_title(phase));
        match phase {
            Phase::Lex => {
                let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
                for t in &tokens {
                    let d = format!("{:?}", t.kind);
                    let k = d.split(['(', ' ']).next().unwrap_or(&d).to_string();
                    *kinds.entry(k).or_default() += 1;
                }
                println!(
                    "The lexer turned {} bytes of source into {} tokens.",
                    source.len(),
                    tokens.len()
                );
                for (k, n) in kinds {
                    println!("  {k:<14} {n}");
                }
            }
            Phase::Parse => {
                println!(
                    "The parser produced {} top-level statements.",
                    ast.statements.len()
                );
                for stmt in &ast.statements {
                    match stmt {
                        Statement::InputDecl(d) => println!(
                            "  input     {}{}",
                            d.name,
                            d.ty.as_ref().map(|t| format!(": {t}")).unwrap_or_default()
                        ),
                        Statement::ExternPort(p) => println!(
                            "  extern    {}: {}{}",
                            p.name,
                            p.typ,
                            if p.default.is_some() {
                                " (with default)"
                            } else {
                                ""
                            }
                        ),
                        Statement::Cursor(c) => println!(
                            "  cursor    {}{}",
                            c.name,
                            if c.over.is_some() { " over ..." } else { "" }
                        ),
                        Statement::ModuleDef(m) => println!(
                            "  module    {}({} params) -> ({} outputs), {} body statements",
                            m.name,
                            m.params.len(),
                            m.outputs.len(),
                            m.body.len()
                        ),
                        Statement::Pragma { name, .. } => println!("  pragma    {name}"),
                        Statement::For(f) => println!(
                            "  for       {} {{ {} statements }}",
                            f.source.to_text(),
                            f.body.len()
                        ),
                        Statement::TypeDef(t) => {
                            println!("  type      {} := {}", t.name, t.ty.to_text())
                        }
                        Statement::Tile(t) => println!(
                            "  tile      {} : {} ({} pieces)",
                            t.name,
                            t.encoding.as_deref().unwrap_or("text"),
                            t.pieces.len()
                        ),
                        Statement::Binding(b) => {
                            let mods = modifier_suffix(&b.modifier);
                            let targets = if b.targets.len() > 1 {
                                format!("({})", b.targets.join(", "))
                            } else {
                                b.targets.join("")
                            };
                            println!("  binding   {targets} := {}{mods}", expr_summary(&b.value));
                        }
                    }
                }
                println!(
                    "Every function call in a binding becomes a node; every name becomes a wire."
                );
            }
            Phase::Inputs => {
                let names = program.input_names();
                println!(
                    "The program has {} input slots. Coordinates are advanced by put_coordinates; externs are written by the host or a parent scope.",
                    names.len()
                );
                for (i, n) in names.iter().enumerate() {
                    let kind = program
                        .input_kind(i)
                        .map(|k| format!("{k:?}"))
                        .unwrap_or_default();
                    // The type the input reports, by index as by
                    // name: a converted input's readers' type, not
                    // its `Dyn` slot (input_variance.md §11).
                    let ty = program
                        .input_port_type_by_idx(i)
                        .map(|t| format!("{t:?}"))
                        .unwrap_or_default();
                    let default = program
                        .input_default_by_idx(i)
                        .map(|v| {
                            format!(
                                " default {}",
                                display_as(v, program.input_port_type_by_idx(i))
                            )
                        })
                        .unwrap_or_default();
                    println!("  [{i}] {n:<24} {ty:<8} {kind}{default}");
                }
            }
            Phase::Modules => {
                let inlined: Vec<_> = events
                    .iter()
                    .filter(|e| matches!(e, CompileEvent::ModuleInlined { .. }))
                    .collect();
                if inlined.is_empty() {
                    println!("No modules were inlined. Every call resolved to a registered node.");
                }
                for e in inlined {
                    if let CompileEvent::ModuleInlined { name, nodes_added } = e {
                        println!(
                            "  module {name} was inlined, adding {nodes_added} nodes. The module boundary no longer exists in the graph."
                        );
                    }
                }
            }
            Phase::Wires => {
                println!(
                    "The assembler resolved every reference to a wire. {} nodes, {} wires, average in-degree {:.2}.",
                    program.node_count(),
                    program.wire_count(),
                    program.avg_degree()
                );
                for i in 0..program.node_count() {
                    let meta = program.node_meta(i);
                    let ins: Vec<String> = program.node_wiring(i).iter().map(wire_label).collect();
                    let outs: Vec<String> = meta
                        .outs
                        .iter()
                        .map(|o| format!("{}:{:?}", o.name, o.typ))
                        .collect();
                    println!(
                        "  [{i:>3}] {:<28} <- ({})  -> {}",
                        meta.name,
                        ins.join(", "),
                        outs.join(", ")
                    );
                }
                let resolved = events
                    .iter()
                    .filter(|e| matches!(e, CompileEvent::BindingResolved { .. }))
                    .count();
                if resolved > 0 {
                    println!("{resolved} bindings were resolved to node types by name.");
                }
            }
            Phase::Types => {
                let adapters: Vec<_> = events
                    .iter()
                    .filter(|e| {
                        matches!(
                            e,
                            CompileEvent::TypeAdapterInserted { .. }
                                | CompileEvent::TypeWidening { .. }
                        )
                    })
                    .collect();
                println!(
                    "Every port has a PortType and every wire was checked before the kernel could run."
                );
                if adapters.is_empty() {
                    println!("No adapters were needed: every wire already matched its port.");
                }
                for e in adapters {
                    match e {
                        CompileEvent::TypeAdapterInserted {
                            from_node,
                            to_node,
                            adapter,
                        } => {
                            println!("  {adapter} was inserted between {from_node} and {to_node}.")
                        }
                        CompileEvent::TypeWidening { from, to, context } => {
                            println!("  {from} widened to {to} at {context}.")
                        }
                        _ => {}
                    }
                }
                let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
                for i in 0..program.node_count() {
                    for o in &program.node_meta(i).outs {
                        *by_type.entry(format!("{:?}", o.typ)).or_default() += 1;
                    }
                }
                println!("Output ports by type:");
                for (t, n) in by_type {
                    println!("  {t:<10} {n}");
                }
            }
            Phase::Lifecycle => {
                let consts = program.const_outputs();
                let shared = program.shared_outputs();
                println!(
                    "Values are classified by when they may change. Const wires are computed once at scope init; dynamic wires are computed per cycle; shared wires live in cells visible across fibers."
                );
                println!(
                    "  const   {}",
                    if consts.is_empty() {
                        "(none)".to_string()
                    } else {
                        consts.join(", ")
                    }
                );
                println!(
                    "  shared  {}",
                    if shared.is_empty() {
                        "(none)".to_string()
                    } else {
                        shared.join(", ")
                    }
                );
                let dynamic: Vec<&str> = program
                    .own_output_names()
                    .into_iter()
                    .filter(|n| !consts.contains(n) && !shared.contains(n))
                    .collect();
                println!(
                    "  dynamic {}",
                    if dynamic.is_empty() {
                        "(none)".to_string()
                    } else {
                        dynamic.join(", ")
                    }
                );
                let init_ports: usize = (0..program.node_count())
                    .map(|i| program.node_meta(i).ins.iter().filter(|s| matches!(s, Slot::Wire(p) if p.lifecycle == polydat::ast::Lifecycle::Init)).count())
                    .sum();
                println!(
                    "{init_ports} wire ports require init-time values; wiring a cycle-time value to one is an assembly error."
                );
            }
            Phase::Constants => {
                println!(
                    "Constants are baked into nodes at assembly. Init-time expressions were folded before the graph was frozen."
                );
                let mut baked = 0;
                for i in 0..program.node_count() {
                    let meta = program.node_meta(i);
                    for s in &meta.ins {
                        if let Slot::Const { name, value } = s {
                            baked += 1;
                            println!("  {}.{name} = {value:?}", meta.name);
                        }
                    }
                }
                if baked == 0 {
                    println!("  no baked constants");
                }
                for e in events {
                    if let CompileEvent::ConstantFolded { node, value } = e {
                        println!("  folded {node} to {value}");
                    }
                }
            }
            Phase::Fusion => {
                let fusions: Vec<_> = events
                    .iter()
                    .filter(|e| matches!(e, CompileEvent::FusionApplied { .. }))
                    .collect();
                println!(
                    "Fusion replaces chains of nodes with single nodes so dispatch happens once per chain."
                );
                if fusions.is_empty() {
                    println!("  no fusion patterns matched");
                }
                for e in fusions {
                    if let CompileEvent::FusionApplied {
                        pattern,
                        nodes_replaced,
                    } = e
                    {
                        println!("  {pattern} replaced {nodes_replaced} nodes");
                    }
                }
            }
            Phase::Engines => {
                println!(
                    "A kernel runs the program as regions. A native segment is a run of nodes compiled to one native function; on the interpreter it is a cone, dispatched as a single node. A closure step is one node running its generated closure. An interpreted node is one the interpreter dispatches itself."
                );
                println!(
                    "A run drives the {} engine: {}. Its regions, in the order it runs them:",
                    compiled.run_engine, compiled.run_plan
                );
                print_regions(&compiled.run_regions);
                println!("The region that produces each output:");
                for name in program.own_output_names() {
                    if let Some((index, region)) = compiled.run_regions.region_of_output(name) {
                        println!("  {name:<24} [{index:>3}] {}", region.kind);
                    }
                }
                let runs_the_interpreter =
                    matches!(compiled.run_engine, KernelEngine::Interpreter(_));
                if !runs_the_interpreter {
                    let interpreter = program.engine_regions();
                    println!(
                        "For comparison, the {} engine places the same program as {}. That program is what the other phases describe; a run does not use it.",
                        KernelEngine::Interpreter(program.cone_mode()),
                        interpreter.plan()
                    );
                    print_regions(&interpreter);
                }
                let cone_lines: Vec<&String> = compiled
                    .audit
                    .iter()
                    .filter(|(_, m)| m.contains("cone"))
                    .map(|(_, m)| m)
                    .collect();
                if cone_lines.is_empty() {
                    println!(
                        "The interpreter's cone extractor reported nothing; either cones are off or no run of nodes qualified."
                    );
                } else {
                    println!("The interpreter's cone extraction:");
                    for m in cone_lines {
                        println!("  {m}");
                    }
                }
                println!(
                    "The most compiled form each node has, whichever engine runs it and wherever that engine places it:"
                );
                for e in events {
                    if let CompileEvent::CompileLevelSelected { node, level } = e {
                        println!("  {node} selected {level}");
                    }
                }
            }
            Phase::Provenance => {
                println!(
                    "Provenance records which inputs can invalidate each output. A pull only recomputes nodes reachable from a changed input."
                );
                for name in program.own_output_names() {
                    let Some((node, _)) = program.resolve_output(name) else {
                        continue;
                    };
                    let deps: Vec<String> = program
                        .input_provenance_for(node)
                        .map(|m| m.iter_ones().map(&input_name).collect())
                        .unwrap_or_default();
                    println!(
                        "  {name:<24} <- {}",
                        if deps.is_empty() {
                            "(constant)".to_string()
                        } else {
                            deps.join(", ")
                        }
                    );
                }
            }
            Phase::Outputs => {
                let manifest = extract_manifest(program);
                println!(
                    "The program exposes {} named outputs. A pull by name resolves to a node and port.",
                    manifest.len()
                );
                for e in manifest {
                    let (n, p) = program.resolve_output(&e.name).unwrap_or((0, 0));
                    println!(
                        "  {:<24} {:?}{}  (node {n} port {p})",
                        e.name,
                        e.port_type,
                        modifier_suffix(&e.modifier)
                    );
                }
                let se = program.outputs_with_side_effects();
                if !se.is_empty() {
                    println!("Outputs with side effects: {}", se.join(", "));
                }
                for s in program.cursor_schemas() {
                    println!(
                        "  cursor {} range {:?} projections {}",
                        s.name,
                        s.range,
                        s.projections.len()
                    );
                }
                println!("Deterministic: {}", program.is_deterministic());
            }
            Phase::Tiles => {
                let tiles: Vec<_> = events
                    .iter()
                    .filter(|e| matches!(e, CompileEvent::TileCompiled { .. }))
                    .collect();
                let holes: Vec<_> = events
                    .iter()
                    .filter(|e| matches!(e, CompileEvent::TileHoleTyped { .. }))
                    .collect();
                if tiles.is_empty() {
                    println!("No tiles in this program.");
                } else {
                    println!(
                        "Each tile compiled to a skeleton: static runs copied whole, encoded holes, branches, and projections whose bodies are programs of their own."
                    );
                    for e in &tiles {
                        if let CompileEvent::TileCompiled {
                            tile,
                            encoding,
                            statics,
                            static_bytes,
                            holes,
                            branches,
                            projections,
                            bodies,
                        } = e
                        {
                            println!(
                                "  {tile:<12} {encoding}: {statics} static run(s) totalling {static_bytes} bytes, {holes} hole(s), {branches} branch(es), {projections} projection(s)"
                            );
                            for (i, body) in bodies.iter().enumerate() {
                                println!("               projection body {i}:");
                                for line in body.lines() {
                                    println!("                 {line}");
                                }
                            }
                        }
                    }
                    println!(
                        "Every hole was typed before the tile compiled: a declared type wins, otherwise the wire's type; the hole's position says what the encoding expects there, and the two pick the encoder."
                    );
                    for e in holes {
                        if let CompileEvent::TileHoleTyped {
                            tile,
                            hole,
                            wire_type,
                            declared,
                            expectation,
                            encoder,
                            adapter,
                        } = e
                        {
                            let declared = declared
                                .as_ref()
                                .map(|d| format!(", declared {d}"))
                                .unwrap_or_default();
                            let adapter = adapter
                                .as_ref()
                                .map(|a| format!("  adapter {a}"))
                                .unwrap_or_default();
                            println!("  {tile:<12} ${{{hole}}}");
                            println!(
                                "               wire {wire_type}{declared}; expects {expectation}"
                            );
                            println!("               -> {encoder}{adapter}");
                        }
                    }
                }
            }
            Phase::Traversals => {
                let ts = program.traversals();
                let ps = program.producers();
                if ts.is_empty() && ps.is_empty() {
                    println!("No for forms. Every statement compiled into the one program above.");
                } else {
                    println!(
                        "Each for body is one program for the life of the parent, keyed by where it appears. Activation only allocates state over it."
                    );
                    for p in ps {
                        println!(
                            "  producer {} := for {}  (line {})",
                            p.name, p.source_text, p.span.line
                        );
                    }
                    explain_traversals(ts, 1);
                }
            }
        }
        println!();
    }

    // Each warning once, as a line of text: the build's own, an empty
    // comprehension source and a fold that wraps among them, and the
    // compile's other warnings (an extern with no default, an unknown
    // pragma).
    let mut warnings: Vec<String> = Vec::new();
    for message in compiled.events.warnings().iter().map(|w| w.message()) {
        if !warnings.contains(&message) {
            warnings.push(message);
        }
    }
    if !warnings.is_empty() {
        println!("== warnings ==");
        for w in warnings {
            println!("  {w}");
        }
    }
    Ok(())
}

fn explain_traversals(ts: &[polydat::dsl::traversal::Traversal], indent: usize) {
    let pad = "  ".repeat(indent);
    for t in ts {
        let elems: Vec<String> = t
            .elements
            .iter()
            .map(|(n, ty)| format!("{n}:{ty:?}"))
            .collect();
        let cascade: Vec<String> = t
            .cascade
            .iter()
            .map(|(n, ty)| format!("{n}:{ty:?}"))
            .collect();
        println!(
            "{pad}for {}  (line {}, col {})",
            t.source_text, t.span.line, t.span.col
        );
        println!(
            "{pad}  elements {}",
            if elems.is_empty() {
                "(none)".to_string()
            } else {
                elems.join(", ")
            }
        );
        println!(
            "{pad}  cascade  {}",
            if cascade.is_empty() {
                "(none)".to_string()
            } else {
                cascade.join(", ")
            }
        );
        println!(
            "{pad}  program  {} nodes, {} outputs, {} nested traversals",
            t.program.node_count(),
            t.program.output_count(),
            t.program.traversals().len()
        );
        explain_traversals(t.program.traversals(), indent + 2);
    }
}

fn phase_title(p: Phase) -> &'static str {
    match p {
        Phase::Lex => "lex: source to tokens",
        Phase::Parse => "parse: tokens to statements",
        Phase::Inputs => "inputs: coordinate and extern slots",
        Phase::Modules => "modules: inlining and translation",
        Phase::Wires => "wires: nodes and their connections",
        Phase::Types => "types: port checking and adapters",
        Phase::Lifecycle => "lifecycle: const, dynamic, and shared values",
        Phase::Constants => "constants: baked and folded values",
        Phase::Fusion => "fusion: chains collapsed to single nodes",
        Phase::Engines => "engines: where each node runs",
        Phase::Provenance => "provenance: which inputs invalidate which outputs",
        Phase::Outputs => "outputs: the manifest",
        Phase::Traversals => "traversals: for bodies compiled once per lexical position",
        Phase::Tiles => "tiles: how each hole is typed and encoded",
    }
}

fn expr_summary(e: &polydat::dsl::ast::Expr) -> String {
    let s = polydat::dsl::pprint::pp_expr(e).replace('\n', " ");
    if s.chars().count() > 96 {
        format!("{}...", s.chars().take(96).collect::<String>())
    } else {
        s
    }
}

// ---------------------------------------------------------------------------
// viz
// ---------------------------------------------------------------------------

fn viz(args: VizArgs) -> Result<(), String> {
    install_audit(false);
    let source = read_source(&args.compile.file)?;
    // The graph drawn is the program `run` would compile under the same
    // flags: read with the same tile defaults, and refused with the same
    // error when it does not compile.
    let ast = parse_program(&source, &args.compile)?;
    compile_ast(&ast, &source, &args.compile, false, true)?;
    let out = match args.format {
        VizFormat::Dot => polydat::viz::ast_to_dot(&ast)?,
        VizFormat::Mermaid => polydat::viz::ast_to_mermaid(&ast)?,
        VizFormat::Svg => polydat::viz::ast_to_svg(&ast)?,
    };
    print!("{out}");
    Ok(())
}

/// `value` as text, read by the type its wire declares: an `f32` or
/// `f16` is carried as its bit pattern in `Value::U64` and is written
/// as the float it holds, as the emitted rows write it (type_system.md
/// §2.3), by [`polydat::ast::Value::to_display_string_as`]. A value
/// whose type is not known is written in its display form.
fn display_as(value: &polydat::ast::Value, declared: Option<polydat::ast::PortType>) -> String {
    match declared {
        Some(t) => value.to_display_string_as(t),
        None => value.to_display_string(),
    }
}

/// An activation driven cycle by cycle through the `Kernel` trait,
/// whichever engine it runs on.
trait CycleKernel {
    fn count(&self) -> u64;
    fn at(&mut self, i: u64) -> &mut dyn Kernel;
}

impl CycleKernel for Activation<Box<dyn Kernel>> {
    fn count(&self) -> u64 {
        self.cycle_count()
    }
    fn at(&mut self, i: u64) -> &mut dyn Kernel {
        self.cycle(i)
    }
}

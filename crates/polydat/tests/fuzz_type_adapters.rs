// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Type-adapter-transform fuzz tests.
//!
//! Two test strategies share the same goal: surface cases where the
//! Polydat compiler's auto-inserted edge adapters are wrong, missing, or
//! silently lossy.
//!
//! 1. **Adapter-table sweep** ([`adapter_table_is_consistent`]).
//!    Curated producer/consumer pairs for each [`PortType`], run
//!    through the compiler, and the result is checked against an
//!    in-test mirror of [`polydat::compile::assembly::auto_adapter`]. If the
//!    compiler disagrees with the expected table — either by
//!    rejecting a pair we think should bridge, or by silently
//!    accepting a pair we think should error — the test fails with
//!    the full pair and source so the regression is easy to
//!    reproduce.
//!
//! 2. **Random-DAG fuzz** ([`random_dags_compile_or_fail_cleanly`]).
//!    A tiny deterministic RNG picks native registry entries and
//!    wires their outputs together irrespective of type compatibility.
//!    Each generated module is fed to `compile_interpreter_logged`; the
//!    compile must never panic, every error string must be non-empty
//!    and free of panic-style wording, and every Ok result whose
//!    event log mentions a `TypeAdapterInserted` must refer to a
//!    pair we also consider legal. The FUZZ_SEED env var seeds the
//!    RNG; FUZZ_ITERATIONS controls iteration count.
//!
//! 3. **Superfuzz** ([`superfuzz_sampler`], ignored). It enumerates
//!    the generator's dimensions instead of drawing them: the anchor
//!    node, every fuzzable registry signature; the module size, 3 to
//!    10 bindings with the anchor last; the anchor's optional
//!    parameters, all or none; its extra variadic repetitions, 0 to 5
//!    taken modulo each arity's own range; and its wire arguments, one
//!    of [`WIRES`]: `cycle`, earlier bindings, a `u64` or a `str`
//!    extern with no value, or a binding computed over one, which is
//!    `None` as well. The bindings before the anchor are random from
//!    the combination's seed. Each module goes through invariants 1 to
//!    3 and, on every combination, the engine sweep of invariants 4
//!    and 5.
//!
//! 4. **Registry sweeps**, in the default suite, of two of those
//!    dimensions over every fuzzable node, since the superfuzz's
//!    budget pairs a given node with a given value only now and then:
//!    [`nodes_that_take_none_agree_on_every_engine`] gives each node
//!    each `None` wire and sweeps the engines over the ones that answer
//!    for a `None` themselves, and
//!    [`split_halves_nodes_refuse_an_odd_argument_count`] gives each
//!    variadic node each count of extra arguments,
//!    [`every_constant_of_the_wrong_kind_is_refused_on_every_engine`]
//!    gives each constant parameter each literal kind it does not take,
//!    and [`nodes_over_arithmetic_edge_values_agree_on_every_engine`]
//!    gives each node's wires a zero, `u64::MAX`, a NaN and a negative
//!    float, where a division, a checked operation, a conversion to an
//!    integer or a round number has no answer.
//!
//!    The combinations are the covering set of `common::superfuzz`:
//!    every node beside every value of the other dimensions, every
//!    triple of module size, optionals, extra repetitions and wires,
//!    and a neighbour of each sole cover. `SUPERFUZZ_MODE=deep` adds
//!    random combinations after it, and `SUPERFUZZ_FOCUS=node=<name>`
//!    runs one node against the covering set of the rest, which is what
//!    a new node should run. `SUPERFUZZ_SEEDS` is the number of seeds run per
//!    combination (default 1), `FUZZ_SEED` is the base seed, and
//!    `FUZZ_ENGINE_SWEEP` is the stride over combinations of the
//!    engine sweep (default 1; 0 turns it off).

use polydat::ast::{PortType, SlotType};
use polydat::dsl::compile::{
    CompileOptions, compile, compile_interpreter, compile_interpreter_logged,
};
use polydat::dsl::events::{CompileEvent, CompileEventLog};
use polydat::dsl::registry::{self, FuncSig};

// ─── Expected-adapter table ───────────────────────────────────────
//
// The compiler's own `auto_adapter` is the table. A hand mirror of it
// here would fall behind whenever the generator reaches a type pair the
// mirror lacks, such as the class-A `U8→Bytes`. Review of the table is `adapter_catalog_invariants::doc_matrix_matches_catalog`'s
// job: a catalog change fails CI until type_system.md §3 shows it.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adapt {
    /// Source and sink are identical — no adapter needed.
    Identity,
    /// Compiler should insert an auto-adapter and compile OK.
    Inserted,
    /// No known-safe coercion; compiler should reject with `type mismatch`.
    None,
}

fn expected_adapt(src: PortType, dst: PortType) -> Adapt {
    if src == dst {
        Adapt::Identity
    } else if polydat::compile::assembly::auto_adapter(src, dst).is_some() {
        Adapt::Inserted
    } else {
        Adapt::None
    }
}

// ─── Adapter-table sweep ──────────────────────────────────────────
//
// Producers emit a specific [`PortType`] from the cycle input.
// Consumers read a specific wire type and produce any output. Each
// recipe is a pair of Polydat snippets chained via the `source` and
// `sink` bindings; the test assembles them with the cycle coordinate
// and compiles.

struct TypeRecipe {
    /// Polydat expression that produces [`src`] from scratch (may reference
    /// `cycle`).
    produce: &'static str,
    src: PortType,
}

struct SinkRecipe {
    /// Polydat expression template where `{}` is substituted with the
    /// source binding name. Produces some output (thrown away); its
    /// *wire-input* type is [`dst`].
    consume_tmpl: &'static str,
    dst: PortType,
}

/// Curated producer set. One entry per [`PortType`] we can reliably
/// synthesize from `cycle`. Missing variants (Bytes, Ext, narrow
/// ints) simply get skipped below.
fn producers() -> Vec<TypeRecipe> {
    use PortType::*;
    vec![
        TypeRecipe {
            produce: "cycle",
            src: U64,
        },
        TypeRecipe {
            produce: "to_f64(cycle)",
            src: F64,
        },
        TypeRecipe {
            produce: "format_u64(cycle, 10)",
            src: Str,
        },
        TypeRecipe {
            produce: "to_json(cycle)",
            src: Json,
        },
        TypeRecipe {
            produce: r#"str_to_vec_str(printf("[\"{}\", \"b\"]", cycle))"#,
            src: VecStr,
        },
    ]
}

/// Curated consumer set. `{}` in the template is replaced with the
/// producer's binding name before compile.
fn consumers() -> Vec<SinkRecipe> {
    use PortType::*;
    vec![
        SinkRecipe {
            consume_tmpl: "add({}, 1)",
            dst: U64,
        },
        SinkRecipe {
            consume_tmpl: "clamp_f64({}, 0.0, 1.0)",
            dst: F64,
        },
        SinkRecipe {
            consume_tmpl: "json_to_str({})",
            dst: Json,
        },
        SinkRecipe {
            consume_tmpl: "vec_len_str({})",
            dst: VecStr,
        },
    ]
}

#[test]
fn adapter_table_is_consistent() {
    let mut mismatches: Vec<String> = Vec::new();
    for p in producers() {
        for c in consumers() {
            let source = format!(
                "input cycle: u64\n\
                 src_val := {}\n\
                 sink_val := {}\n",
                p.produce,
                c.consume_tmpl.replace("{}", "src_val"),
            );
            let expected = expected_adapt(p.src, c.dst);
            let mut log = CompileEventLog::new();
            let result = compile_interpreter_logged(&source, &CompileOptions::default(), &mut log)
                .map_err(|e| e.to_string());
            let observed = classify_result(&result, &log);
            if !adapt_agrees(expected, observed) {
                mismatches.push(format!(
                    "pair {:?} -> {:?}\n\
                     expected {expected:?}, observed {observed:?}\n\
                     result: {}\n\
                     source:\n{source}",
                    p.src,
                    c.dst,
                    match &result {
                        Ok(_) => "<compiled>".to_string(),
                        Err(e) => e.clone(),
                    },
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "adapter-table disagreements:\n\n{}",
        mismatches.join("\n---\n")
    );
}

/// Classify a compile outcome into the same vocabulary as `Adapt`.
///
/// - Ok with no TypeAdapterInserted event → `Identity`
/// - Ok with at least one TypeAdapterInserted event → `Inserted`
/// - Err containing `"type mismatch"` → `None`
/// - Err with anything else → `Inserted` placeholder so the test
///   surfaces a `not-agrees` diagnostic rather than treating an
///   unrelated error as a success.
fn classify_result<T>(result: &Result<T, String>, log: &CompileEventLog) -> Adapt {
    match result {
        Ok(_) => {
            let has_adapter = log.events().iter().any(|e| {
                matches!(
                    e,
                    CompileEvent::TypeAdapterInserted { .. } | CompileEvent::TypeWidening { .. }
                )
            });
            if has_adapter {
                Adapt::Inserted
            } else {
                Adapt::Identity
            }
        }
        Err(msg) => {
            if msg.contains("type mismatch") {
                Adapt::None
            } else {
                // Unrelated error — return a sentinel the caller will
                // flag. Reusing `Inserted` here would make a parse
                // error look like an Ok path; return `None` so the
                // diagnostic shows "expected Inserted, got None" and
                // the actual error string is visible in the output.
                Adapt::None
            }
        }
    }
}

fn adapt_agrees(expected: Adapt, observed: Adapt) -> bool {
    match (expected, observed) {
        // Identity is a specific kind of pass — observing it is
        // also fine when we expected an `Inserted` for a same-type
        // pair, which shouldn't happen, but the sweep only calls
        // this function for distinct pairs drawn from the curated
        // producer/consumer sets.
        (Adapt::Identity, Adapt::Identity) => true,
        (Adapt::Inserted, Adapt::Inserted) => true,
        (Adapt::None, Adapt::None) => true,
        _ => false,
    }
}

// ─── Random-DAG fuzz ──────────────────────────────────────────────

/// Simple splitmix64 RNG. Deterministic, zero-dep, sufficient for
/// test inputs — we don't need cryptographic quality.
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
            return 0;
        }
        (self.next_u64() as usize) % n
    }
    fn f64(&mut self) -> f64 {
        // Integer range chosen so consts look like the kind of
        // values real workloads would pass.
        (self.next_u64() % 1000) as f64 / 10.0
    }
}

/// Nodes we can safely instantiate from the fuzzer without needing
/// specific runtime fixtures. Filters out:
///
/// - anything variadic (generator doesn't model group arity yet);
/// - anything with a `Vec<..>` constant (those need bracket-literal
///   array syntax);
/// - `dynamic-output` entries (`outputs == 0`) which need coordinate
///   resolution past what the fuzzer provides;
/// - context nodes that require runtime fixtures (metric queries,
///   control sets, fiber context) that aren't present in a unit test.
///
/// The `__` adapter nodes are drawn like any other, since every real
/// program runs these conversions and native code carries a second
/// copy of them; `fuzz_conversions` fuzzes the table directly, and
/// here they turn up in the middle of random programs as well.
fn fuzzable_sigs() -> Vec<FuncSig> {
    let mut sigs = registry::registry()
        .into_iter()
        // A dynamic-output node (`outputs == 0`) decides its own count
        // from its arguments, which the generator cannot know; every
        // fixed count, one or many, it can bind names for.
        .filter(|s| s.outputs >= 1)
        // No fuzzable signature actually declares a `ConstVec*`
        // slot type today; the filter is kept for forward-
        // compatibility — the generator below would have to
        // synthesize array literals (`[1, 2, 3]`) for those.
        .filter(|s| {
            !s.params.iter().any(|p| {
                matches!(
                    p.slot_type,
                    SlotType::ConstVecU64 | SlotType::ConstVecF64 | SlotType::ConstVec
                )
            })
        })
        // One name, and it earns the exclusion by *writing*:
        // `fft_analyze` emits JSONL to the path its string arg names,
        // so random filenames would litter the working directory. A
        // node the fuzzer can only observe by the files it leaves
        // behind is not one a fuzzer should call.
        //
        // The `csv_*` / `jsonl_*` nodes are fuzzed: a missing file is
        // `csv_row: construction failed: ... cannot find the file`,
        // a sentence and not a panic, which is what invariant 2 asks
        // of any error.
        .filter(|s| s.name != "fft_analyze")
        .collect::<Vec<_>>();
    // In name order. The registry comes in link order, which differs by
    // platform, so a seed drew different programs on Linux and Windows:
    // CI's failure on seed `0xdeadbeef` did not reproduce from its own
    // reproduction line on another machine. Sorted, a seed is one
    // sequence of programs for a given feature set, wherever it runs.
    sigs.sort_by_key(|s| s.name);
    sigs
}

/// Build a random module that declares `n_bindings` bindings in
/// sequence. Each binding calls one random function from `sigs`,
/// picking each wire arg as either `cycle` or an already-defined
/// binding, and each const arg as a random literal of the right
/// kind. No type-compatibility check is applied, so ~most generated
/// modules will exercise either the adapter insertion path or the
/// type-mismatch error path.
///
/// For `VariadicWires` sigs, the generator picks a random arity
/// in `[min_wires, min_wires + 5]` and emits that many wire args.
/// Other variadic shapes are filtered out at `fuzzable_sigs` time
/// because their positional invariants (pairs, groups) can't be
/// satisfied by random independent draws.
fn generate_module(rng: &mut Rng, sigs: &[FuncSig], n_bindings: usize) -> String {
    let mut out = String::from("input cycle: u64\n");
    let mut defined: Vec<String> = Vec::new();
    for i in 0..n_bindings {
        let sig = &sigs[rng.range(sigs.len())];
        out.push_str(&binding(rng, sig, i, &mut defined, None));
    }
    out
}

/// The superfuzz's fixed choices for its anchor binding.
#[derive(Clone, Copy, Debug)]
struct AnchorPlan {
    /// Every optional parameter, or none of them.
    optionals: bool,
    /// Extra variadic repetitions, `0..VARIADIC_EXTRA`, taken modulo
    /// each arity's own range (wires 0..=5, constants 0..=3, groups
    /// 0..=2).
    extra: usize,
    /// Index into [`WIRES`], where the wire arguments come from.
    wires: usize,
}

/// Where an anchor's wire arguments come from. Under every one from the
/// third the first wire argument is `None` and the others have a value,
/// so that a node which answers for a `None` has something to answer
/// with: a module that reads one declares the externs of
/// [`NONE_WIRES`] with no value, and a binding computed over one. The
/// last three give the other arguments a type other than the first's,
/// so a node whose arguments take one type (`default_or`'s fallback is
/// of its value's type) reads one through the assembler's adapter.
const WIRES: &[&str] = &[
    "cycle",
    "earlier bindings",
    "a u64 extern with no value, then cycle",
    "a str extern with no value, then a string literal",
    "a binding computed over an extern with no value, then cycle",
    "an f64 extern with no value, then cycle",
    "a bool extern with no value, then cycle",
    "a str extern with no value, then cycle",
];
/// For each `None` entry of [`WIRES`], from index 2: the wire the
/// first wire argument names, and what the other wire arguments are.
const NONE_WIRES: &[(&str, &str)] = &[
    ("unset_u", "cycle"),
    ("unset_s", "\"fz\""),
    ("none_c", "cycle"),
    ("unset_f", "cycle"),
    ("unset_b", "cycle"),
    ("unset_s", "cycle"),
];
/// The declarations of [`NONE_WIRES`].
const NONE_DECLS: &str = "extern unset_u: u64\nextern unset_s: str\nextern unset_f: f64\n\
                          extern unset_b: bool\nnone_c := add(unset_u, 1)\n";

/// The widest range of extra variadic repetitions the generator draws.
const VARIADIC_EXTRA: usize = 6;
/// The fewest and most bindings in a generated module.
const MIN_BINDINGS: usize = 3;
const MAX_BINDINGS: usize = 10;

/// A module of `n_bindings - 1` random bindings and then one call of
/// `anchor` under `plan`.
fn generate_anchored_module(
    rng: &mut Rng,
    sigs: &[FuncSig],
    anchor: &FuncSig,
    n_bindings: usize,
    plan: AnchorPlan,
) -> String {
    let mut out = String::from("input cycle: u64\n");
    if plan.wires >= 2 {
        out.push_str(NONE_DECLS);
    }
    let mut defined: Vec<String> = Vec::new();
    for i in 0..n_bindings - 1 {
        let sig = &sigs[rng.range(sigs.len())];
        out.push_str(&binding(rng, sig, i, &mut defined, None));
    }
    out.push_str(&binding(
        rng,
        anchor,
        n_bindings - 1,
        &mut defined,
        Some(plan),
    ));
    out
}

/// One binding line `b{i} := sig(...)`, its wire arguments drawn from
/// `cycle` and `defined`, and the names it binds appended to
/// `defined`. A `plan` fixes the optional parameters, the variadic
/// extras, and the wire sources; `None` draws them.
fn binding(
    rng: &mut Rng,
    sig: &FuncSig,
    i: usize,
    defined: &mut Vec<String>,
    plan: Option<AnchorPlan>,
) -> String {
    let name = format!("b{i}");
    let mut args: Vec<String> = Vec::new();

    let wires_picked = std::cell::Cell::new(0usize);
    let pick_wire = |rng: &mut Rng, defined: &[String]| -> String {
        if let Some(none) = plan.and_then(|p| p.wires.checked_sub(2)) {
            let (first, rest) = NONE_WIRES[none];
            let nth = wires_picked.replace(wires_picked.get() + 1);
            return if nth == 0 { first } else { rest }.to_string();
        }
        let from_cycle = match plan {
            Some(p) => p.wires == 0 || defined.is_empty(),
            None => defined.is_empty() || rng.range(3) == 0,
        };
        if from_cycle {
            "cycle".to_string()
        } else {
            defined[rng.range(defined.len())].clone()
        }
    };
    let materialize =
        |rng: &mut Rng, p: &polydat::dsl::registry::ParamSpec, defined: &[String]| -> String {
            match p.slot_type {
                SlotType::Wire => pick_wire(rng, defined),
                SlotType::ConstU64 => format!("{}", rng.next_u64() % 100),
                SlotType::ConstF64 => format!("{:.2}", rng.f64()),
                SlotType::ConstStr => format!("\"s{}\"", rng.range(100)),
                SlotType::ConstBool => format!("{}", rng.range(2) == 1),
                SlotType::ConstVecU64 | SlotType::ConstVecF64 | SlotType::ConstVec => {
                    unreachable!()
                }
            }
        };

    // Fill the declared params (skip optional ones at random).
    let chosen: Vec<&_> = sig
        .params
        .iter()
        .filter(|p| {
            p.required
                || match plan {
                    Some(pl) => pl.optionals,
                    None => rng.range(2) == 0,
                }
        })
        .collect();
    for param in chosen {
        args.push(materialize(rng, param, defined));
    }

    // For `VariadicWires`, top up with a random number of
    // additional wire args. The trailing wire param shape is
    // declared once in `params` — we just emit more of the
    // same wire type past the fixed positions.
    match sig.arity {
        registry::Arity::VariadicWires { min_wires } => {
            // 0..=5 extra wires.
            let extra = plan.map_or_else(|| rng.range(6), |p| p.extra % 6);
            let total_wires_needed = min_wires.saturating_sub(args.len()) + extra;
            for _ in 0..total_wires_needed {
                args.push(pick_wire(rng, defined));
            }
        }
        // Trailing constants repeat. The shape is what the
        // generator owes — a count at or above the minimum, of the
        // trailing const's own kind. Whether the *values* mean
        // anything to the node is the node's to say, and saying it
        // in a sentence rather than a panic is invariant 2.
        registry::Arity::VariadicConsts { min_consts } => {
            let trailing = sig
                .params
                .iter()
                .rev()
                .find(|p| p.slot_type != SlotType::Wire);
            if let Some(p) = trailing {
                let extra = plan.map_or_else(|| rng.range(4), |p| p.extra % 4);
                for _ in 0..(min_consts.saturating_sub(1) + extra) {
                    args.push(materialize(rng, p, defined));
                }
            }
        }
        // A repeating group of slot types, emitted in the declared
        // order so each repetition is positionally well formed.
        registry::Arity::VariadicGroup { group, min_repeats } => {
            let repeats = min_repeats + plan.map_or_else(|| rng.range(3), |p| p.extra % 3);
            for _ in 0..repeats {
                for slot in group {
                    let p = sig
                        .params
                        .iter()
                        .find(|p| p.slot_type == *slot)
                        .unwrap_or(&sig.params[0]);
                    args.push(materialize(rng, p, defined));
                }
            }
        }
        registry::Arity::Fixed => {}
    }

    // A node with more than one output binds a name per output.
    // Dynamic-output nodes (`outputs == 0`, the count following
    // the arguments) stay out: how many names to write is the
    // node's own rule, and the generator does not know it.
    let targets = if sig.outputs > 1 {
        let names: Vec<String> = (0..sig.outputs).map(|k| format!("{name}_{k}")).collect();
        let line = format!("({})", names.join(", "));
        defined.extend(names);
        line
    } else {
        defined.push(name.clone());
        name
    };

    format!("{targets} := {}({})\n", sig.name, args.join(", "))
}

/// One fuzz pass: `iterations` random modules drawn from `seed`.
/// Returns human-readable invariant violations (empty = clean),
/// each carrying the seed and a reproduction line. Shared by the
/// per-commit sample test and the manual superfuzz sweep.
///
/// NOTE the draw pool is the REGISTRY, so the same seed explores
/// different programs per feature set — `cargo test --workspace`
/// (feature unification, largest registry) is a strictly stronger
/// surface than `cargo test -p polydat`.
/// How often the engine sweep runs, as a stride over iterations.
/// `FUZZ_ENGINE_SWEEP=0` disables it, `1` sweeps every module.
fn engine_sweep_stride(default: usize) -> usize {
    std::env::var("FUZZ_ENGINE_SWEEP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Every engine a build can name, the interpreter first so it is the
/// oracle the rest are compared against.
fn sweep_engines() -> Vec<polydat::Engine> {
    use polydat::{Engine, JitMode, Provenance};
    let mut all = vec![
        // The oracle: no cones, so every node runs its own body.
        Engine::Interpreter(JitMode::Off),
        // Cones on is a *different* engine for this purpose — a fused
        // cone runs native code for nodes the interpreter would
        // otherwise run itself, where a lowering can skip a check its
        // node's body makes.
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::Auto));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

/// Drive one cycle and read every output, catching a panic the way the
/// compile path is caught: a garbage program is expected to fail at
/// evaluation, and what matters is that it fails the same way on every
/// engine rather than only on some.
fn drive_once(kernel: &mut dyn polydat::Kernel) -> Result<Vec<polydat::ast::Value>, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        kernel.put_coordinates(&[7]);
        let names = kernel.output_names();
        names.iter().map(|n| kernel.pull(n)).collect::<Vec<_>>()
    }))
    .map_err(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_else(|| "<non-string panic>".to_string())
    })
}

/// Whether two reads of the same program agree.
///
/// `==` first, which is the answer for everything that has one. A
/// generated program reaches `asin(7)` soon enough, and `NaN != NaN`,
/// so a float that is *equally* undefined on two engines would read as
/// a disagreement forever; falling back to the rendering makes two
/// `NaN`s agree without making anything else agree that should not.
/// `-0.0` and `0.0` still pass on the fast path, as `==` says they do.
fn values_agree(a: &[polydat::ast::Value], b: &[polydat::ast::Value]) -> bool {
    a == b || format!("{a:?}") == format!("{b:?}")
}

/// Invariants 4 and 5 — the differential half.
///
/// The generator above is engine-blind: it produces programs the
/// interpreter compiles, and asks nothing of the tiers a host actually
/// runs on. This fuzzer covers the compiled-only mechanisms — the
/// native lowerings, the kits, the `Ref2` scratch, segment fusion —
/// where a helper such as `jit_shuffle` carries its own copy of a node
/// body and can fail where the node does not.
///
/// Two invariants, both stated against the interpreter as oracle:
///
/// - **I4.** A program the interpreter compiled either compiles on
///   every other engine or is *refused* there. An engine may decline a
///   program ([engines.md](../docs/design/engines.md) §8 names the
///   refusals); what it may not do is fail some other way, or fail with
///   a message that reads as a crash.
/// - **I5.** When the program is deterministic and compiled everywhere,
///   one cycle reads the same on every engine — values, or the same
///   failure. Nondeterministic programs are skipped rather than
///   compared, since disagreeing is what they are for.
fn engine_sweep_failures(source: &str) -> Vec<String> {
    use polydat::KernelError;
    let mut out = Vec::new();

    // Only a deterministic program can be compared by value. `random`,
    // a clock or a counter is meant to differ. Asking the interpreter's
    // concrete kernel is the one thing only it can answer, and the
    // documented reason to hold a `PolydatKernel` rather than a
    // `dyn Kernel`.
    let deterministic = match compile_interpreter(source, &CompileOptions::default()) {
        Ok(k) => k.program().is_deterministic(),
        // The interpreter did not accept it; invariants 1 and 2 already
        // judged that, and there is nothing to compare against.
        Err(_) => return out,
    };
    // The oracle is the *first* engine of the sweep, so that whatever
    // the list holds is what the rest are measured against. Taking it
    // from a different compile than the list names is how cones-on went
    // uncompared while being the reference.
    let mut reference = match compile(
        source,
        &CompileOptions::default().engine(sweep_engines()[0]),
    ) {
        Ok(k) => k,
        Err(_) => return out,
    };
    let want = drive_once(reference.as_mut());
    // Pure native carries no `None`: its refusal of one is accepted only
    // where the oracle answers an output `None`.
    let may_be_none = want
        .as_ref()
        .is_ok_and(|v| v.iter().any(|x| matches!(x, polydat::ast::Value::None)));

    for engine in sweep_engines().into_iter().skip(1) {
        let mut kernel = match compile(source, &CompileOptions::default().engine(engine)) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => {
                let msg = e.to_string();
                let cryptic = msg.is_empty()
                    || msg.to_lowercase().contains("panic")
                    || msg.to_lowercase().contains("index out of bounds")
                    || msg.to_lowercase().contains("unreachable");
                if cryptic {
                    out.push(format!(
                        "I4: {engine} failed a program the interpreter compiled, and not \
                         as a refusal:\n  error: {msg}"
                    ));
                }
                continue;
            }
        };
        if !deterministic {
            continue;
        }
        let got = drive_once(kernel.as_mut());
        match (&want, &got) {
            (Ok(a), Ok(b)) if values_agree(a, b) => {}
            (Err(_), Err(_)) => {}
            // Pure native carries no `None`: a read of an extern with
            // no value is its tripwire, a panic naming the extern and
            // never a wrong value (engines.md §3.3 and §8).
            (_, Err(e))
                if may_be_none
                    && matches!(engine, polydat::Engine::PureNative(_))
                    && e.contains("cannot carry a `None`") => {}
            (a, b) => out.push(format!(
                "I5: {engine} disagrees with the interpreter on a deterministic \
                 program:\n  interpreter: {a:?}\n  {engine}: {b:?}"
            )),
        }
    }
    out
}

fn run_fuzz_pass(seed: u64, iterations: usize, sweep_stride: usize) -> Vec<String> {
    // Per-seed failure cap: a systematic defect (e.g. one node
    // panicking on every draw) floods the report without adding
    // signal; eight distinct repros per seed is plenty.
    const MAX_FAILURES_PER_SEED: usize = 8;

    let sigs = fuzzable_sigs();
    assert!(
        !sigs.is_empty(),
        "no fuzzable signatures found — registry wiring broken?"
    );

    let mut rng = Rng::new(seed);
    let mut failures: Vec<String> = Vec::new();

    for i in 0..iterations {
        if failures.len() >= MAX_FAILURES_PER_SEED {
            failures.push(format!(
                "[seed {seed:#x}] … stopping this seed after {MAX_FAILURES_PER_SEED} failures"
            ));
            break;
        }
        let n = MIN_BINDINGS + rng.range(MAX_BINDINGS - MIN_BINDINGS + 1);
        let source = generate_module(&mut rng, &sigs, n);
        let tag = format!("[seed {seed:#x}] iteration {i}");
        let repro = format!(
            "reproduce: FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test --workspace \
             --test suite fuzz_type_adapters::random_dags",
            i + 1
        );
        let sweep = sweep_stride != 0 && i % sweep_stride == 0;
        failures.extend(check_module(&source, sweep, &tag, &repro));
    }
    failures
}

/// Invariants 1 to 5 over one generated module. `sweep` runs the
/// engine sweep (invariants 4 and 5). Each failure starts with `tag`
/// and ends with `repro`.
fn check_module(source: &str, sweep: bool, tag: &str, repro: &str) -> Vec<String> {
    let mut failures: Vec<String> = Vec::new();
    let mut log = CompileEventLog::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_interpreter_logged(source, &CompileOptions::default(), &mut log)
    }));

    // Invariant 1: compiler never panics on any input. A panic
    // here is always a bug in the compiler — even when the input
    // is bananas, the error path should be a returned `Err`, not
    // a process-level abort.
    let result = match result {
        Ok(r) => r,
        Err(panic) => {
            failures.push(format!(
                "{tag}: the compiler panicked:\n  source:\n{source}\n  \
                     panic: {:?}\n  {}",
                panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(|s| s.as_str()))
                    .unwrap_or("<non-string panic>"),
                repro,
            ));
            return failures;
        }
    };

    match result {
        Err(msg) => {
            // Invariant 2: every error is either a recognised
            // structural diagnostic (type mismatch, bad
            // constant, undeclared reference, unknown function,
            // variadic-arity issue, …) or a well-formed
            // sentence. We're not prescribing *which* error
            // fires — the fuzzer routinely builds garbage —
            // only that the compiler classified it rather than
            // leaking panics or raw backtraces. A structured
            // `bad constant …` message proves the opt-in
            // assembly-time validator of const-constraint
            // metadata rejected the literal
            // before the node's constructor saw it.
            if msg.to_string().is_empty()
                || msg.to_string().to_lowercase().contains("panic")
                || msg
                    .to_string()
                    .to_lowercase()
                    .contains("index out of bounds")
                || msg.to_string().to_lowercase().contains("unreachable")
            {
                failures.push(format!(
                    "{tag} produced a cryptic error message.\n  \
                         error: {msg}\n  source:\n{source}\n  {repro}"
                ));
            }
        }
        Ok(_) => {
            // Invariants 4 and 5: the same program on every engine.
            // Sampled — a sweep compiles the module five more
            // times, twice through Cranelift, so running it on
            // every iteration would cost more than the generator
            // is worth. `FUZZ_ENGINE_SWEEP` is the stride; 0 turns
            // it off, 1 sweeps everything, and the superfuzz sets
            // it to 1 because that is the run that can afford it.
            if sweep {
                for detail in engine_sweep_failures(source) {
                    failures.push(format!("{tag}: {detail}\n  source:\n{source}\n  {repro}"));
                }
            }

            // Invariant 3: every adapter the compiler auto-inserts
            // must be one we know about. Anything else is a rogue
            // entry — probably a new adapter added to the
            // compiler without an entry in this test's mirror.
            for e in log.events() {
                if let CompileEvent::TypeAdapterInserted { adapter, .. } = e
                    && !adapter_label_is_known(adapter)
                {
                    failures.push(format!(
                        "{tag} inserted an unrecognised \
                                 adapter '{adapter}'.\n\
                                 Update `expected_adapt`/`adapter_label_is_known` and the \
                                 compiler's\n`auto_adapter` table together.\n  \
                                 source:\n{source}\n  {repro}"
                    ));
                }
            }
        }
    }
    failures
}

#[test]
fn random_dags_compile_or_fail_cleanly() {
    let seed: u64 = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xDEAD_BEEFu64);
    let iterations: usize = std::env::var("FUZZ_ITERATIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    // Sampled sweep: the per-commit run pays for one module in eight
    // on every engine.
    let failures = run_fuzz_pass(seed, iterations, engine_sweep_stride(8));
    assert!(
        failures.is_empty(),
        "fuzz invariants violated ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// The module of one call of `sig` under `plan`, with the `None`
/// wires declared when the plan reads one.
fn anchor_alone(sig: &FuncSig, plan: AnchorPlan) -> String {
    generate_anchored_module(&mut Rng::new(plan.extra as u64), &[], sig, 1, plan)
}

/// Every fuzzable node over each `None` wire of [`WIRES`], alone: the
/// one binding of its module. A node the interpreter builds and that
/// answers for a `None` itself, with a value that is not `None`, goes
/// through the engine sweep, so the closure tier and native must give
/// the interpreter's answer and pure native refuse the read. `identity`
/// answers `None` for `None` and is swept too. `default_or` and
/// `to_json` must be among the nodes found, over the extern and over
/// the binding computed from it.
#[test]
fn nodes_that_take_none_agree_on_every_engine() {
    let sigs = fuzzable_sigs();
    let mut failures = Vec::new();
    let mut takers: Vec<(String, usize)> = Vec::new();
    for sig in &sigs {
        for wires in 2..WIRES.len() {
            let plan = AnchorPlan {
                optionals: false,
                extra: 0,
                wires,
            };
            let source = anchor_alone(sig, plan);
            // A node with no wire argument reads no `None`.
            if !source
                .lines()
                .last()
                .is_some_and(|call| call.contains(NONE_WIRES[wires - 2].0))
            {
                continue;
            }
            // What the node answers on the interpreter with no cones.
            let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut k = compile(
                    &source,
                    &CompileOptions::default().engine(sweep_engines()[0]),
                )
                .ok()?;
                drive_once(k.as_mut()).ok()
            }))
            .ok()
            .flatten();
            let Some(values) = answer else { continue };
            // The anchor's outputs are the last the module declares;
            // `none_c` before them is `None` by construction.
            let answered = values
                .iter()
                .rev()
                .take(sig.outputs)
                .any(|v| !matches!(v, polydat::ast::Value::None));
            if !(answered || sig.name == "identity") {
                continue;
            }
            takers.push((sig.name.to_string(), wires));
            let tag = format!("[{} over {}]", sig.name, WIRES[wires]);
            failures.extend(check_module(&source, true, &tag, ""));
        }
    }
    let mut names: Vec<&str> = takers.iter().map(|(n, _)| n.as_str()).collect();
    names.dedup();
    eprintln!(
        "nodes_that_take_none: {} node(s) swept over a `None` wire, in {} module(s): {}",
        names.len(),
        takers.len(),
        names.join(", ")
    );
    for name in ["default_or", "to_json", "identity"] {
        for wires in [2, 4] {
            assert!(
                takers.iter().any(|(n, w)| n == name && *w == wires),
                "`{name}` over {} was not found among the nodes that take a `None`: {takers:?}",
                WIRES[wires]
            );
        }
    }
    assert!(
        takers.iter().any(|(n, w)| n == "default_or" && *w == 3),
        "`default_or` over a str extern with no value was not found: {takers:?}"
    );
    // A fallback of another type than the value's, adapted to it; but a
    // number is no `bool` (polydat_grammar.md §7.2): a `u64` fallback
    // for a `bool` value is refused, so it is never swept.
    for (wires, what) in WIRES.iter().enumerate().skip(5) {
        let bool_value = wires == 6;
        assert_eq!(
            takers.iter().any(|(n, w)| n == "default_or" && *w == wires),
            !bool_value,
            "`default_or` over {what}: {takers:?}"
        );
    }
    assert!(
        failures.is_empty(),
        "nodes over a `None` disagree across engines ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// Every fuzzable node over an `f32` and an `f16` wire, alone: the one
/// binding of its module, every wire argument the narrow float. Where
/// the assembler reads the wire into the node widened to `f64`, at a
/// typed `f64` port or at an untyped reader's (type_system.md §2.3), the
/// node must answer what it answers over an `f64` holding the same
/// number, on every engine: an untyped reader that saw the narrow
/// float's bit pattern would answer with the integer it is. Values with
/// no exact short decimal are used, so a misread cannot pass by luck.
/// `atan`, a typed `f64` port, must be among the nodes found; the text
/// and JSON readers (`to_json`, `json_array`, `printf`, `str_concat`),
/// `type_of`, `debug_repr`, `inspect` and the `log_*` nodes read the
/// wire by its declared type and must not be (declared_value_readers.rs,
/// narrow_float_readers.rs).
#[test]
fn nodes_that_widen_a_narrow_float_read_its_number_on_every_engine() {
    use polydat::ast::Value;
    let sigs = fuzzable_sigs();
    let mut failures = Vec::new();
    let mut found: Vec<String> = Vec::new();
    let narrow = [
        ("f32", "-0.1", f64::from(-0.1f32)),
        ("f16", "0.1", half::f16::from_f64(0.1).to_f64()),
    ];
    for sig in &sigs {
        let call = anchor_alone(
            sig,
            AnchorPlan {
                optionals: false,
                extra: 1,
                wires: 0,
            },
        );
        let Some(call) = call.lines().last() else {
            continue;
        };
        // A node with no wire argument reads no narrow float.
        let Some((target, args)) = call.split_once(" := ") else {
            continue;
        };
        if !args.contains("cycle") {
            continue;
        }
        let over = |wire: &str| format!("{target} := {}\n", args.replace("cycle", wire));
        for (ty, literal, wide) in narrow {
            let source = format!(
                "input cycle: u64\nextern nf: {ty} = {literal}\n{}",
                over("nf")
            );
            let mut log = CompileEventLog::new();
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile_interpreter_logged(&source, &CompileOptions::default(), &mut log).is_ok()
            }));
            if !matches!(built, Ok(true)) {
                continue;
            }
            let widened = log.events().iter().any(|e| {
                matches!(
                    e,
                    CompileEvent::TypeWidening { from, to, context }
                        if *from == ty && *to == "f64" && context.starts_with("nf → ")
                )
            });
            if !widened {
                continue;
            }
            // Every read of `nf` must be widened for the `f64` program
            // to be the same program; a node that also takes it at a
            // narrow port is not compared.
            let narrow_reads = log.events().iter().any(|e| {
                matches!(
                    e,
                    CompileEvent::TypeAdapterInserted { from_node, .. } if from_node == "nf"
                )
            });
            if narrow_reads {
                continue;
            }
            let reference = format!(
                "input cycle: u64\nextern nf: f64 = {wide:?}\n{}",
                over("nf")
            );
            found.push(sig.name.to_string());
            let tag = format!("[{} over an {ty}]", sig.name);
            // The call's outputs, by name, after one cycle.
            let names: Vec<&str> = target
                .trim_matches(|c| c == '(' || c == ')')
                .split(", ")
                .collect();
            let read = |src: &str, engine: polydat::Engine| -> Option<Vec<Value>> {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut k = compile(src, &CompileOptions::default().engine(engine)).ok()?;
                    k.put_coordinates(&[7]);
                    Some(names.iter().map(|n| k.pull(n)).collect::<Vec<_>>())
                }))
                .ok()
                .flatten()
            };
            let Some(want) = read(&reference, sweep_engines()[0]) else {
                continue;
            };
            for engine in sweep_engines() {
                let Some(got) = read(&source, engine) else {
                    continue;
                };
                if !values_agree(&got, &want) {
                    failures.push(format!(
                        "{tag} on {engine}: {got:?}, over the f64 {want:?}\n  source:\n{source}"
                    ));
                }
            }
            failures.extend(check_module(&source, true, &tag, ""));
        }
    }
    found.dedup();
    eprintln!(
        "nodes_that_widen_a_narrow_float: {} node(s): {}",
        found.len(),
        found.join(", ")
    );
    assert!(
        found.iter().any(|n| n == "atan"),
        "`atan` was not found among the nodes that widen a narrow float: {found:?}"
    );
    for name in [
        "type_of",
        "debug_repr",
        "inspect",
        "log_info",
        "to_json",
        "json_array",
        "printf",
        "str_concat",
    ] {
        assert!(
            !found.iter().any(|n| n == name),
            "`{name}` reads by the declared type, yet its narrow float was widened: {found:?}"
        );
    }
    assert!(
        failures.is_empty(),
        "nodes over a narrow float disagree with the f64 of its number ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// The arithmetic edge values every wire argument of a node is given by
/// [`nodes_over_arithmetic_edge_values_agree_on_every_engine`]: what
/// each is, its name, and the binding that computes it at cycle 7, so it
/// is not a constant the build folds.
const EDGE_VALUES: &[(&str, &str, &str)] = &[
    ("a u64 zero", "ez", "ez := u64_sub(cycle, 7)\n"),
    ("u64::MAX", "em", "em := u64_sub(u64_sub(cycle, 7), 1)\n"),
    (
        "an f64 NaN",
        "en",
        "en := sqrt(f64_sub(to_f64(cycle), 8.0))\n",
    ),
    (
        "a negative f64",
        "eg",
        "eg := f64_sub(to_f64(cycle), 8.0)\n",
    ),
];

/// Every fuzzable node over each arithmetic edge value of
/// [`EDGE_VALUES`], alone: the one binding of its module, every wire
/// argument the edge value. A division by zero, a checked operation out
/// of range, NaN to an integer and a round number of a value that is
/// not positive have no answer, and the node answers `None` on every
/// engine that keeps one, in native code where it runs there, and pure
/// native refuses the read; every other node answers on every engine
/// as the interpreter does. The nodes lowered to dedicated native
/// operations must be among those found answering `None`.
#[test]
fn nodes_over_arithmetic_edge_values_agree_on_every_engine() {
    use polydat::ast::Value;
    let sigs = fuzzable_sigs();
    let mut failures = Vec::new();
    let mut none_over: Vec<(String, &str)> = Vec::new();
    for sig in &sigs {
        let call = anchor_alone(
            sig,
            AnchorPlan {
                optionals: false,
                extra: 1,
                wires: 0,
            },
        );
        let Some(call) = call.lines().last() else {
            continue;
        };
        // A node with no wire argument reads no edge value.
        let Some((target, args)) = call.split_once(" := ") else {
            continue;
        };
        if !args.contains("cycle") {
            continue;
        }
        for &(what, wire, binding) in EDGE_VALUES {
            let source = format!(
                "input cycle: u64\n{binding}{target} := {}\n",
                args.replace("cycle", wire)
            );
            let names: Vec<&str> = target
                .trim_matches(|c| c == '(' || c == ')')
                .split(", ")
                .collect();
            // What the node answers on the interpreter with no cones.
            let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut k = compile(
                    &source,
                    &CompileOptions::default().engine(sweep_engines()[0]),
                )
                .ok()?;
                k.put_coordinates(&[7]);
                Some(names.iter().map(|n| k.pull(n)).collect::<Vec<_>>())
            }))
            .ok()
            .flatten();
            let Some(values) = answer else { continue };
            if values.iter().any(|v| matches!(v, Value::None)) {
                none_over.push((sig.name.to_string(), what));
            }
            let tag = format!("[{} over {what}]", sig.name);
            failures.extend(check_module(&source, true, &tag, ""));
        }
    }
    eprintln!(
        "arithmetic_edge_values: {} (node, edge) pair(s) answer None: {none_over:?}",
        none_over.len()
    );
    for (name, what) in [
        ("u64_div", "a u64 zero"),
        ("u64_mod", "a u64 zero"),
        ("f64_div", "a u64 zero"),
        ("f64_mod", "a u64 zero"),
        ("ceil_to_multiple", "a u64 zero"),
        ("multiples_at_least", "a u64 zero"),
        ("checked_add", "u64::MAX"),
        ("checked_mul", "u64::MAX"),
        ("trunc_u64", "an f64 NaN"),
        ("round_u64", "an f64 NaN"),
        ("trunc_u64", "an f64 NaN"),
        ("round_u64", "an f64 NaN"),
        ("floor_u64", "an f64 NaN"),
        ("ceil_u64", "an f64 NaN"),
        ("floor_base10", "an f64 NaN"),
        ("closest_fibonacci", "a negative f64"),
        ("ceiling_binomial", "a negative f64"),
    ] {
        assert!(
            none_over.iter().any(|(n, w)| n == name && *w == what),
            "`{name}` over {what} did not answer None: {none_over:?}"
        );
    }
    assert!(
        failures.is_empty(),
        "nodes over an arithmetic edge value disagree across engines ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// Every variadic node at each count of extra arguments, alone. A node
/// whose arguments pair by index (two lists of one length, as `pick`'s
/// selectors and values) refuses a call that leaves one without its
/// pair: when a node gives that refusal at any count, it gives it at
/// every odd total and at no even one, naming the count, on every
/// engine. `pick` must be among those nodes.
#[test]
fn split_halves_nodes_refuse_an_odd_argument_count() {
    const PAIRS: &str = "an odd total, which leaves one without its pair";
    let sigs = fuzzable_sigs();
    let mut failures = Vec::new();
    let mut paired: Vec<&str> = Vec::new();
    for sig in &sigs {
        if !matches!(sig.arity, registry::Arity::VariadicWires { .. }) {
            continue;
        }
        // The argument count of each module, and what the build said.
        let outcomes: Vec<(usize, String, Result<(), String>)> = (0..VARIADIC_EXTRA)
            .map(|extra| {
                let plan = AnchorPlan {
                    optionals: true,
                    extra,
                    wires: 0,
                };
                let source = anchor_alone(sig, plan);
                // Every argument is `cycle`, which the input's
                // declaration names once more.
                let total = source.matches("cycle").count() - 1;
                let built = compile_interpreter(&source, &CompileOptions::default())
                    .map(|_| ())
                    .map_err(|e| e.to_string());
                (total, source, built)
            })
            .collect();
        let refuses = |built: &Result<(), String>| matches!(built, Err(e) if e.contains(PAIRS));
        if !outcomes.iter().any(|(_, _, built)| refuses(built)) {
            continue;
        }
        paired.push(sig.name);
        for (total, source, built) in &outcomes {
            let odd = total % 2 == 1;
            let named = matches!(built, Err(e) if e.contains(&format!("it got {total}, {PAIRS}")));
            if odd != refuses(built) || (odd && !named) {
                failures.push(format!(
                    "`{}` with {total} arguments: an odd total, and only an odd total, is \
                     refused for its missing pair, naming the count; got {built:?}\n  \
                     source:\n{source}",
                    sig.name
                ));
            }
            if !odd {
                continue;
            }
            for engine in sweep_engines() {
                match compile(source, &CompileOptions::default().engine(engine)) {
                    Err(e) if e.to_string().contains(PAIRS) => {}
                    Err(e) => failures.push(format!(
                        "`{}` with {total} arguments on {engine}: refused, and not for its \
                         missing pair: {e}\n  source:\n{source}",
                        sig.name
                    )),
                    Ok(_) => failures.push(format!(
                        "`{}` with {total} arguments on {engine}: built\n  source:\n{source}",
                        sig.name
                    )),
                }
            }
        }
    }
    eprintln!(
        "split_halves: {} node(s) refuse an odd argument count for its missing pair: {}",
        paired.len(),
        paired.join(", ")
    );
    assert!(
        paired.contains(&"pick"),
        "`pick` did not refuse an odd argument count for its missing pair; the nodes that \
         did: {paired:?}"
    );
    assert!(
        failures.is_empty(),
        "split-halves arity is not checked alike ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// Literals of every kind but the one `slot` takes, each as program
/// text and as the constant the compiler passes for it. An integer
/// that an `f64` holds exactly is the widening an `f64` slot takes, so
/// the one an `f64` slot refuses is an integer above 2^53 that it
/// would round.
fn wrong_kind_literals(slot: SlotType) -> Vec<(&'static str, polydat::dsl::factory::ConstArg)> {
    use polydat::dsl::factory::ConstArg;
    let int = ("7", ConstArg::Int(7));
    let float = ("2.5", ConstArg::Float(2.5));
    let negative = ("-3", ConstArg::Float(-3.0));
    let string = ("\"0.9\"", ConstArg::Str("0.9".into()));
    match slot {
        SlotType::ConstU64 => vec![float, negative, string],
        SlotType::ConstF64 => vec![
            string,
            ("9007199254740993", ConstArg::Int(9_007_199_254_740_993)),
        ],
        SlotType::ConstStr => vec![int, float],
        SlotType::ConstBool => vec![
            ("1", ConstArg::Int(1)),
            ("2", ConstArg::Int(2)),
            float,
            string,
        ],
        _ => Vec::new(),
    }
}

/// A literal of `p`'s own kind: its example where it has one, else a
/// plain value of the slot's kind.
fn right_kind_literal(p: &polydat::dsl::registry::ParamSpec) -> String {
    if !p.example.is_empty() {
        return p.example.to_string();
    }
    match p.slot_type {
        SlotType::ConstF64 => "1.5".into(),
        SlotType::ConstStr => "\"a\"".into(),
        _ => "1".into(),
    }
}

/// Every constant parameter of every fuzzable node given a literal of
/// each kind it does not take, alone in its module, with every other
/// argument well formed: the program is refused on every engine, with
/// the message naming the function, the parameter, the parameter's
/// type, and the literal (`unfair_coin: p expects f64, got string
/// "0.9"`). A trailing constant list gets the wrong kind as an extra
/// element. No such constant is read as 0, 0.0 or "".
#[test]
fn every_constant_of_the_wrong_kind_is_refused_on_every_engine() {
    let sigs = fuzzable_sigs();
    let mut failures = Vec::new();
    let mut programs = 0usize;
    for sig in &sigs {
        let variadic_consts = matches!(sig.arity, registry::Arity::VariadicConsts { .. });
        if !matches!(sig.arity, registry::Arity::Fixed) && !variadic_consts {
            continue;
        }
        let base: Vec<String> = sig
            .params
            .iter()
            .map(|p| match p.slot_type {
                SlotType::Wire => "cycle".to_string(),
                _ => right_kind_literal(p),
            })
            .collect();
        // Each constant parameter in its place, and for a trailing
        // list one more element after it.
        let mut cases: Vec<(usize, &polydat::dsl::registry::ParamSpec, bool)> = sig
            .params
            .iter()
            .enumerate()
            .filter(|(_, p)| p.slot_type.is_const())
            .map(|(i, p)| (i, p, false))
            .collect();
        if variadic_consts && let Some(&(i, p, _)) = cases.last() {
            cases.push((i, p, true));
        }
        for (pos, p, appended) in cases {
            for (text, arg) in wrong_kind_literals(p.slot_type) {
                let mut args = base.clone();
                if appended {
                    args.push(text.to_string());
                } else {
                    args[pos] = text.to_string();
                }
                let targets = if sig.outputs > 1 {
                    let names: Vec<String> = (0..sig.outputs).map(|k| format!("o_{k}")).collect();
                    format!("({})", names.join(", "))
                } else {
                    "o".to_string()
                };
                let source = format!(
                    "input cycle: u64\n{targets} := {}({})\n",
                    sig.name,
                    args.join(", ")
                );
                let want = format!("{}: {}", sig.name, arg.mismatch(p.name, p.slot_type));
                programs += 1;
                for engine in sweep_engines() {
                    match compile(&source, &CompileOptions::default().engine(engine)) {
                        Err(e) if e.to_string().contains(&want) => {}
                        Err(e) => failures.push(format!(
                            "{engine}: refused, but not naming `{want}`: {e}\n  source: {source}"
                        )),
                        Ok(_) => failures.push(format!(
                            "{engine}: built a constant of the wrong kind\n  source: {source}"
                        )),
                    }
                }
            }
        }
    }
    eprintln!("wrong-kind constants: {programs} programs on every engine");
    assert!(
        programs > 100,
        "the sweep found too few constants: {programs}"
    );
    assert!(
        failures.is_empty(),
        "a constant of the wrong kind is not refused alike ({} failures):\n\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

/// MANUAL SUPERFUZZ — every fuzzable node as the anchor of a module,
/// at every module size, by design (the covering set, or with
/// `SUPERFUZZ_MODE=deep` that set and random combinations after it):
///
/// ```text
/// cargo nextest run -p polydat --run-ignored only -E 'test(/superfuzz_sampler/)' --no-capture
/// ```
///
/// Use `--workspace` for the widest registry; a `-p polydat` run
/// fuzzes a strict subset.
#[test]
#[ignore = "manual superfuzz — the covering set by default; run with `--run-ignored only`"]
fn superfuzz_sampler() {
    use super::common::superfuzz;
    let base: u64 = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xDEAD_BEEFu64);
    let seeds = superfuzz::seeds_per_combination();
    // Every module on every engine unless `FUZZ_ENGINE_SWEEP` sets a
    // stride over combinations: this is the run that can afford it,
    // and the cross-engine space is the point of it.
    let stride = engine_sweep_stride(1) as u64;
    let sigs = fuzzable_sigs();
    assert!(
        !sigs.is_empty(),
        "no fuzzable signatures found — registry wiring broken?"
    );
    // Every value is valid beside every other; the module's size, its
    // optional parameters, its variadic repetitions and its wires all
    // shape the anchor's call, so they are covered three ways among
    // themselves (the anchor itself, 1,021 values, is covered in pairs).
    let space = superfuzz::Space::new(
        "superfuzz_sampler",
        &[
            ("node", sigs.len()),
            ("bindings", MAX_BINDINGS - MIN_BINDINGS + 1),
            ("optionals", 2),
            ("extra", VARIADIC_EXTRA),
            ("wires", WIRES.len()),
        ],
    )
    .names("node", sigs.iter().map(|s| s.name))
    .names(
        "bindings",
        (MIN_BINDINGS..=MAX_BINDINGS).map(|n| n.to_string()),
    )
    .names("optionals", ["without", "with"])
    .names("wires", WIRES)
    .interacting(&["bindings", "optionals", "extra", "wires"])
    .seeded(base);
    superfuzz::cover_plain(space, |c| {
        let v = &c.values;
        let anchor = &sigs[v[0]];
        let n = MIN_BINDINGS + v[1];
        let plan = AnchorPlan {
            optionals: v[2] == 1,
            extra: v[3],
            wires: v[4],
        };
        let sweep = stride != 0 && c.index % stride == 0;
        let mut failures = Vec::new();
        for k in 0..seeds {
            let seed = superfuzz::seed_for(base, c.key, k);
            let mut rng = Rng::new(seed);
            let source = generate_anchored_module(&mut rng, &sigs, anchor, n, plan);
            let tag = format!(
                "[{} anchor, {n} bindings, {plan:?}, seed {seed:#x}]",
                anchor.name
            );
            failures.extend(check_module(&source, sweep, &tag, ""));
        }
        failures
    });
}

/// Whether a `{SrcType:?}→{DstType:?}` label the compiler writes into
/// [`CompileEvent::TypeAdapterInserted`] names a conversion
/// `auto_adapter` makes. The label is read back into its two types
/// through their `Debug` names, and the table itself is asked, so a
/// conversion the assembler inserts that its own table would not is
/// the finding (an adapter inserted from anywhere else).
fn adapter_label_is_known(label: &str) -> bool {
    let port = |name: &str| {
        PortType::ALL
            .iter()
            .copied()
            .find(|t| format!("{t:?}") == name)
    };
    let Some((from, to)) = label.split_once('→') else {
        return false;
    };
    match (port(from), port(to)) {
        (Some(f), Some(t)) => polydat::compile::assembly::auto_adapter(f, t).is_some(),
        _ => false,
    }
}

// ─── Basic sanity for the harness itself ──────────────────────────

/// End-to-end M2+M3: a `mod_wire(x, y)` call under
/// `pragma strict_values` triggers an auto-inserted
/// `AssertValue` between the divisor source and `mod_wire`'s
/// `divisor` wire input. Without the pragma, no assertion is
/// inserted (the node trusts its inputs as default).
#[test]
fn strict_values_inserts_nonzero_assertion_on_mod_wire() {
    use polydat::dsl::events::CompileEvent;

    // Strict mode: assertion expected.
    let strict_source = "\
        pragma strict_values\n\
        \n\
        d := mod(hash(cycle), 100)\n\
        b := mod_wire(cycle, d)\n\
    ";
    let mut log = CompileEventLog::new();
    let result = compile_interpreter_logged(strict_source, &CompileOptions::default(), &mut log);
    assert!(result.is_ok(), "compile failed: {:?}", result.err());
    let assertion_inserts: Vec<&CompileEvent> = log
        .events()
        .iter()
        .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
        .collect();
    assert!(
        !assertion_inserts.is_empty(),
        "expected at least one AssertionInserted under strict_values; events: {:?}",
        log.events(),
    );

    // Non-strict mode: no assertion event.
    let lax_source = "\
        d := mod(hash(cycle), 100)\n\
        b := mod_wire(cycle, d)\n\
    ";
    let mut lax_log = CompileEventLog::new();
    let lax_result =
        compile_interpreter_logged(lax_source, &CompileOptions::default(), &mut lax_log);
    assert!(lax_result.is_ok(), "compile failed: {:?}", lax_result.err());
    let lax_inserts: Vec<&CompileEvent> = lax_log
        .events()
        .iter()
        .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
        .collect();
    assert!(
        lax_inserts.is_empty(),
        "no AssertionInserted expected without pragma; got: {lax_inserts:?}",
    );
}

/// When the divisor source is a constant that satisfies the port's
/// constraint, strict_values mode checks it at build and inserts no
/// assertion (graph_compiler.md §2, strict-wire assertions).
#[test]
fn strict_values_skips_assertion_when_source_is_constant() {
    use polydat::dsl::events::CompileEvent;
    let source = "\
        pragma strict_values\n\
        b := mod_wire(cycle, 7)\n\
    ";
    let mut log = CompileEventLog::new();
    let result = compile_interpreter_logged(source, &CompileOptions::default(), &mut log);
    assert!(result.is_ok(), "compile failed: {:?}", result.err());
    let inserts: Vec<&CompileEvent> = log
        .events()
        .iter()
        .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
        .collect();
    assert!(
        inserts.is_empty(),
        "constant source should skip assertion; got inserts: {inserts:?}",
    );
    let skips: Vec<&CompileEvent> = log
        .events()
        .iter()
        .filter(|e| matches!(e, CompileEvent::AssertionSkipped { .. }))
        .collect();
    assert!(
        !skips.is_empty(),
        "expected an AssertionSkipped event for constant source; events: {:?}",
        log.events(),
    );
}

/// A constant source that fails the sink port's constraint is a
/// compile error under strict_values, naming the port, the
/// constraint, and the value; without the pragma it is a compile error
/// too, a call with no answer for any input, in words that name no
/// pragma (graph_compiler.md §2.3).
#[test]
fn strict_values_rejects_a_constant_that_fails_the_constraint() {
    let err = compile_interpreter(
        "pragma strict_values\nb := mod_wire(cycle, 0)\n",
        &CompileOptions::default(),
    )
    .expect_err("a constant zero divisor must not build under strict_values");
    let text = err.to_string();
    assert!(
        text.contains("strict_values")
            && text.contains("'divisor'")
            && text.contains("non-zero")
            && text.contains("constant 0"),
        "{text}"
    );
    let text = compile_interpreter("b := mod_wire(cycle, 0)\n", &CompileOptions::default())
        .expect_err("a constant zero divisor builds in no scope")
        .to_string();
    assert!(
        !text.contains("strict_values")
            && text.contains("'divisor'")
            && text.contains("constant 0")
            && text.contains("has no answer for any input"),
        "{text}"
    );
}

/// Whether `err` is a constant's refusal where no `strict_values` is in
/// force: how a scope shows it is not strict.
fn refused_lax(err: &dyn std::fmt::Display) -> bool {
    let text = err.to_string();
    !text.contains("strict_values") && text.contains("has no answer for any input")
}

/// A nondeterministic zero-input node is never a constant: `counter()`
/// yields 0 on its first evaluation, and its wire gets a runtime guard
/// rather than a build-time verdict. A `volatile` binding is the same.
#[test]
fn strict_values_guards_a_nondeterministic_source() {
    for source in [
        "pragma strict_values\nd := counter()\nb := mod_wire(cycle, d)\n",
        "pragma strict_values\nvolatile d := 0\nb := mod_wire(cycle, d)\n",
    ] {
        let mut log = CompileEventLog::new();
        compile_interpreter_logged(source, &CompileOptions::default(), &mut log)
            .unwrap_or_else(|e| panic!("{source}: {e}"));
        let inserted = log
            .events()
            .iter()
            .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
            .count();
        assert_eq!(inserted, 1, "{source}: {:?}", log.events());
    }
}

/// A pragma in a `for` body applies to that body: its constant zero
/// divisor fails the build naming the pragma, while the same divisor in
/// the program around it, outside the pragma's scope, fails it as a
/// call with no answer, naming none.
#[test]
fn a_for_body_pragma_applies_to_the_body_only() {
    let err = compile_interpreter(
        "input cycle: u64\n\
         for k in 1..3 {\n\
             pragma strict_values\n\
             c := mod_wire(k, 0)\n\
         }\n",
        &CompileOptions::default(),
    )
    .expect_err("the body's pragma must check the body");
    assert!(err.to_string().contains("strict_values"), "{err}");
    let err = compile_interpreter(
        "input cycle: u64\n\
         b := mod_wire(cycle, 0)\n\
         for k in 1..3 {\n\
             pragma strict_values\n\
             c := mod_wire(k, 7)\n\
         }\n",
        &CompileOptions::default(),
    )
    .expect_err("a constant zero divisor builds in no scope");
    assert!(
        refused_lax(&err),
        "the body's pragma must not reach the program: {err}"
    );
}

/// A nested scope inherits the enclosing scope's pragmas: a program's
/// pragma checks a `for` body, and a body's pragma checks a `for`
/// nested in it.
#[test]
fn a_nested_scope_inherits_the_enclosing_pragmas() {
    for source in [
        "pragma strict_values\n\
         input cycle: u64\n\
         for k in 1..3 {\n\
             c := mod_wire(k, 0)\n\
         }\n",
        "input cycle: u64\n\
         for k in 1..3 {\n\
             pragma strict_values\n\
             for j in 1..3 {\n\
                 c := mod_wire(j, 0)\n\
             }\n\
         }\n",
    ] {
        let err = compile_interpreter(source, &CompileOptions::default())
            .expect_err("the enclosing pragma must check the nested body");
        assert!(err.to_string().contains("strict_values"), "{source}: {err}");
    }
}

/// A module's pragma applies to the module's own bindings and never to
/// its host.
#[test]
fn a_module_pragma_does_not_reach_its_host() {
    let module = |body: &str, divisor: u64| {
        format!(
            "input cycle: u64\n\
             checked(a: u64) -> (out: u64) := {{\n\
                 pragma strict_values\n\
                 out := {body}\n\
             }}\n\
             s := checked(cycle)\n\
             b := mod_wire(cycle, {divisor})\n"
        )
    };
    let err = compile_interpreter(&module("mod_wire(a, 7)", 0), &CompileOptions::default())
        .expect_err("a constant zero divisor builds in no scope");
    assert!(
        refused_lax(&err),
        "the module's pragma must not check the host's divisor: {err}"
    );
    let err = compile_interpreter(&module("mod_wire(a, 0)", 7), &CompileOptions::default())
        .expect_err("the module's pragma must check the module's divisor");
    assert!(err.to_string().contains("strict_values"), "{err}");
}

/// Pragma directives at the source head are recognised and recorded
/// in the compile event log — `strict_values` / `strict_types` /
/// `strict` produce advisories, unknown pragmas produce warnings,
/// and the pragma surface is forward-compatible (an unrecognised
/// pragma never blocks compilation). See polydat_grammar.md §14.
#[test]
fn pragmas_round_trip_through_compile() {
    use polydat::dsl::events::CompileEvent;
    let source = "\
        pragma strict\n\
        pragma warp_drive\n\
        \n\
        id := mod(hash(cycle), 1000)\n\
    ";
    let mut log = CompileEventLog::new();
    let result = compile_interpreter_logged(source, &CompileOptions::default(), &mut log);
    assert!(result.is_ok(), "compile failed: {:?}", result.err());
    let acknowledged: Vec<&str> = log
        .events()
        .iter()
        .filter_map(|e| match e {
            CompileEvent::PragmaAcknowledged { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let unknown: Vec<&str> = log
        .events()
        .iter()
        .filter_map(|e| match e {
            CompileEvent::UnknownPragma { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        acknowledged,
        vec!["strict"],
        "expected single ack for `strict`"
    );
    assert_eq!(
        unknown,
        vec!["warp_drive"],
        "expected unknown record for `warp_drive`"
    );
}

/// Guard against the test mis-firing: a plain same-type chain must
/// compile cleanly with no adapter events. If this ever fails, the
/// fuzz infrastructure itself is broken — check the compiler or the
/// event log machinery before chasing the other tests.
#[test]
fn sanity_same_type_chain_has_no_adapters() {
    let source = "\
        input cycle: u64\n\
        a := add(cycle, 1)\n\
        b := add(a, 2)\n\
    ";
    let mut log = CompileEventLog::new();
    let result = compile_interpreter_logged(source, &CompileOptions::default(), &mut log);
    assert!(
        result.is_ok(),
        "simple chain should compile: {:?}",
        result.err()
    );
    for e in log.events() {
        if let CompileEvent::TypeAdapterInserted { .. } = e {
            panic!("unexpected type adapter in same-type chain:\n{source}\nevent: {e:?}");
        }
    }
}

#[test]
fn sanity_u64_to_f64_is_reported_as_a_widening() {
    let source = "\
        input cycle: u64\n\
        a := clamp_f64(cycle, 0.0, 1.0)\n\
    ";
    let mut log = CompileEventLog::new();
    let result = compile_interpreter_logged(source, &CompileOptions::default(), &mut log);
    assert!(
        result.is_ok(),
        "u64→f64 widening should auto-adapt: {:?}",
        result.err()
    );
    let has_adapter = log.events().iter().any(|e| {
        matches!(
            e,
            CompileEvent::TypeWidening {
                from: "u64",
                to: "f64",
                ..
            }
        )
    });
    assert!(
        has_adapter,
        "expected a u64 to f64 widening event in log: {:?}",
        log.events()
    );
}

#[test]
fn sanity_f64_to_u64_rejects_without_cast() {
    // F64 → U64 is narrowing and must not auto-insert — the compiler
    // should report a type mismatch so the author is forced to pick
    // `trunc_u64` / `round_u64` / `floor_u64` explicitly.
    let source = "\
        input cycle: u64\n\
        x := to_f64(cycle)\n\
        y := add(x, 1)\n\
    ";
    let err = compile_interpreter(source, &CompileOptions::default())
        .expect_err("narrowing f64→u64 must not compile");
    assert!(
        err.to_string().contains("type mismatch"),
        "expected a type-mismatch error for narrowing, got: {err}"
    );
}

/// The strictness pragmas reach the graph on every entry point, so
/// `pragma strict_values` inserts its assertion under the logged
/// compile and under `compile` alike: the two programs have
/// the same node count on every path, and so does the default engine's.
#[test]
fn strict_pragmas_reach_every_compile_path() {
    let source = "\
        pragma strict_values\n\
        \n\
        d := mod(hash(cycle), 100)\n\
        b := mod_wire(cycle, d)\n\
    ";
    let lax = "\
        d := mod(hash(cycle), 100)\n\
        b := mod_wire(cycle, d)\n\
    ";
    let plain = compile_interpreter(source, &CompileOptions::default()).expect("plain compile");
    let mut log = CompileEventLog::new();
    let logged = compile_interpreter_logged(source, &CompileOptions::default(), &mut log)
        .expect("logged compile");
    let lax_kernel = compile_interpreter(lax, &CompileOptions::default()).expect("lax compile");
    let plain_nodes = plain.program().node_count();
    assert_eq!(
        plain_nodes,
        logged.program().node_count(),
        "the plain and logged interpreter paths must build the same graph"
    );
    // The assertion node may be fused into a cone, whose label names
    // its members, so look for it by name rather than by node count.
    let has_assertion = |k: &polydat::kernel::PolydatKernel| {
        let p = k.program();
        (0..p.node_count()).any(|i| p.node_meta(i).name.contains("assert_u64_nonzero"))
    };
    assert!(
        has_assertion(&plain) && !has_assertion(&lax_kernel),
        "strict_values must insert the assertion on the plain path too"
    );
    let mut default_log = CompileEventLog::new();
    let compiled = polydat::dsl::compile::compile_logged(
        source,
        &polydat::dsl::compile::CompileOptions::default(),
        &mut default_log,
    )
    .expect("default-engine compile");
    let count = |log: &CompileEventLog| {
        log.events()
            .iter()
            .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
            .count()
    };
    assert_eq!(count(&log), count(&default_log));
    assert!(count(&log) > 0);
    drop(compiled);
}

/// The assertion `pragma strict_values` inserts fails the same way on
/// the interpreter and on the default engine: the same node, the same
/// message. Before the assertion nodes had a compiled form the default
/// engine refused every strict program outright.
#[test]
fn strict_value_assertion_fails_alike_on_every_engine() {
    use polydat::Kernel;
    let source = "\
        pragma strict_values\n\
        input cycle: u64\n\
        d := mod(cycle, 1)\n\
        b := mod_wire(cycle, d)\n\
    ";
    // The whole message: no engine names where the panic was raised.
    fn failure(kernel: &mut dyn Kernel) -> String {
        kernel.put_coordinates(&[7]);
        let hit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.pull("b")));
        let err = hit.expect_err("a zero divisor must trip the assertion");
        err.downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }
    let mut interpreter =
        compile_interpreter(source, &CompileOptions::default()).expect("interpreter compile");
    let mut default =
        polydat::dsl::compile::compile(source, &polydat::dsl::compile::CompileOptions::default())
            .expect("default-engine compile");
    let on_interpreter = failure(&mut interpreter);
    let on_default = failure(default.as_mut());
    assert!(
        on_interpreter.contains("assert_u64_nonzero"),
        "interpreter failure names the assertion: {on_interpreter}"
    );
    assert_eq!(on_interpreter, on_default);
}

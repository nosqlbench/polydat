// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Fuzzing the conversion table on every engine.
//!
//! The adapter nodes (`__u64_to_f32`, `__i128_to_u8`, …) are what the
//! assembler inserts between a wire and a port of another type, so
//! nearly every real program runs a few of them. Every other fuzzer
//! skipped them: the node pool and the coverage programs both filter
//! the `__` names out. Native code meanwhile lowered them from a table
//! of its own, a second copy of each node's rule, and it had drifted.
//! It put the f64 bits of a number in an `f32` slot, where every other
//! engine puts the f32 bits.
//!
//! This fuzzer reads the conversion table from the assembler itself
//! ([`boundary_adapter`], the superset of [`auto_adapter`]), so it
//! keeps no list of adapters to fall out of date. A value of a type is
//! produced from `cycle` by the table's own path from `u64`. Each
//! program runs on every engine at edge inputs and at seeded random
//! ones, and every read must agree with the interpreter running the
//! node bodies (cones off): the same value of the same type, or a
//! failure on both.
//!
//! - `every_conversion_agrees_*` takes each pair the table admits
//!   once, exhaustively, dealt over six tests.
//! - `random_conversion_chains_agree_on_every_engine` walks seeded
//!   random chains through the table (`FUZZ_SEED`, `FUZZ_ITERATIONS`),
//!   so a value crosses several representations before it is read.
//!   Every third chain is also read through an input, the entries of
//!   [`ENTRIES`] taken in turn.
//! - `a_converter_agrees_with_to_port_*` writes a value of every type
//!   the table reaches to an opened input of every type the table
//!   converts into, on every engine and in every provenance mode, and
//!   holds each read to `convert::to_port`: the same value, or the same
//!   refusal. Dealt over six tests.
//! - `conversion_superfuzz` is the manual deep run of the chains. Its
//!   dimensions are the anchor conversion, every table entry whose
//!   source type a chain from `u64` reaches; the tail depth, zero
//!   to five further random conversions after the anchor; and the
//!   entry, how the anchor's source value reaches it, one of
//!   [`ENTRIES`]. A combination builds the table's path from `u64` to
//!   the anchor's source, applies the anchor, walks the tail, and
//!   reads the chain at the edge inputs and eight random ones on every
//!   engine. Under an entry other than the computed wire it then
//!   reads the anchor and the tail again over an input the host
//!   writes ([`through_an_input`]): a declared `dyn` extern with one
//!   reader or two of different types, or an extern whose type the
//!   compiler is told it inferred, under each `input_variance`
//!   setting, or a declared extern the chain is read over before the
//!   host first writes it. What the chain reads over the input must
//!   be what it reads over the wire, on every engine. The
//!   combinations are the covering set of `common::superfuzz`: every
//!   pair of an anchor, a tail length and an entry, each made effective
//!   (a value read over the input agrees with the wire's), with the
//!   seeds of [`text_seeds`] giving every source type the shapes its
//!   conversions read, and a neighbour of each sole cover.
//!   `SUPERFUZZ_MODE=deep` adds random combinations after it, and
//!   `SUPERFUZZ_FOCUS=entry=<n>` or `conversion=<node>` runs one value
//!   against the covering set of the rest. `SUPERFUZZ_SEEDS` is the number
//!   of seeds, each a different tail and input set, run per
//!   combination (default 1), and `FUZZ_SEED` is the base seed.

#![cfg(feature = "jit")]

use polydat::ast::{PortType, Value};
use polydat::compile::assembly::{auto_adapter, boundary_adapter};
use polydat::dsl::compile::{CompileOptions, InputVariance, compile};
use polydat::{Engine, JitMode, KernelError, Provenance};
use std::collections::{HashMap, VecDeque};

/// One edge of the conversion graph: the adapter node's name, and
/// whether the assembler inserts it on its own (class A) or only at a
/// boundary.
#[derive(Clone, Debug)]
struct Conversion {
    from: PortType,
    to: PortType,
    node: String,
    auto: bool,
}

/// Every conversion the table admits, read from the assembler.
fn table() -> Vec<Conversion> {
    let mut out = Vec::new();
    for &from in PortType::ALL {
        for &to in PortType::ALL {
            if from == to {
                continue;
            }
            if let Some(n) = boundary_adapter(from, to) {
                out.push(Conversion {
                    from,
                    to,
                    node: n.meta().name.clone(),
                    auto: auto_adapter(from, to).is_some(),
                });
            }
        }
    }
    out
}

/// A step of a chain: the node to call. A chain starts with at most one
/// step that is not a conversion, a seed.
#[derive(Clone, Debug)]
struct Step {
    /// The node called on the previous value, or, for a seed written
    /// over it, the expression with `$prev` where that value goes.
    node: String,
    /// Whether the node is a conversion of the table, and not a seed.
    converts: bool,
}

impl Step {
    /// The call of this step on the value `prev` names.
    fn call(&self, prev: &str) -> String {
        if self.node.contains("$prev") {
            self.node.replace("$prev", prev)
        } else {
            format!("{}({prev})", self.node)
        }
    }
}

/// The seeds of the types whose values the table's path from `u64` does
/// not make, or makes of one shape only, so that the conversions out of
/// them, and out of the lists they parse to, read values.
///
/// - **Text.** The text of a number parses to a number and to nothing
///   else: no list, JSON array, bytes or truth. So the text a chain
///   starts from is, by the input, the number's own text, a JSON array
///   of numbers, one of strings, one of truths, hex, a quoted hex
///   string and `true`:
///   every shape a parse out of `str` takes (type_system.md §3, "Str →
///   X parsers").
/// - **JSON**, that text parsed: a number, an array of numbers or of
///   strings, a string of hex, a boolean, each the shape one extractor
///   out of `json` takes ("Json → X extractors").
/// - **Bytes**: one, two, four, eight and sixteen of them, by the
///   input, the length of each scalar a decode out of `bytes` makes
///   ("Bytes → X parsers"), where the bytes of a `u64` are eight.
/// - **A list of strings**, which neither the text nor the JSON of a
///   number is: an array written around the number's text, with an
///   empty string and one that needs escaping beside it.
///
/// - **A list of truths**, made per cycle by a list literal, at every
///   input: the text holds an array of truths at one input in seven,
///   too few of the inputs a combination reads for every entry.
///
/// The lists of numbers are reached from this text, by the table's
/// parses.
fn text_seeds() -> Vec<(PortType, Step)> {
    const TEXT: &str = r#"[printf("[{}, 2, 3]", mod($prev, 100)), printf("{}", $prev), "7f00", "\"7f00\"", "true", printf("[\"{}\", \"b\"]", $prev), "[true, false, true]"][mod($prev, 7)]"#;
    vec![
        (
            PortType::Str,
            Step {
                node: TEXT.into(),
                converts: false,
            },
        ),
        (
            PortType::Json,
            Step {
                node: format!("__str_to_json({TEXT})"),
                converts: false,
            },
        ),
        (
            PortType::Bytes,
            Step {
                node: r#"__str_to_bytes(["01", "0100", "01000000", "0100000000000000", "01000000000000000000000000000000"][mod($prev, 5)])"#.into(),
                converts: false,
            },
        ),
        (
            PortType::VecBool,
            Step {
                node: "[mod($prev, 2) == 0, true, false]".into(),
                converts: false,
            },
        ),
        (
            PortType::VecStr,
            Step {
                node: r#"str_to_vec_str(printf("[\"{}\", \"\", \"q\\\"é\"]", $prev))"#.into(),
                converts: false,
            },
        ),
    ]
}

impl From<&Conversion> for Step {
    fn from(c: &Conversion) -> Self {
        Step {
            node: c.node.clone(),
            converts: true,
        }
    }
}

/// A node that makes a value of a type no conversion from `u64`
/// reaches. The register types are the case: the table retags one
/// register view as another but makes none from a scalar, since that
/// is a producer's work (`reg_splat_f64`, …). The seed is found by
/// evaluation, not named: the first node, in name order, that takes
/// one wire and no constants, compiles over `cycle`, is deterministic,
/// and whose output has the type.
fn seed_for(ty: PortType) -> Option<Step> {
    use polydat::ast::SlotType;
    use polydat::dsl::compile::compile_interpreter;
    let mut sigs = polydat::dsl::registry::registry();
    sigs.sort_by_key(|s| s.name);
    sigs.into_iter()
        .filter(|s| s.outputs == 1 && !s.is_variadic())
        .filter(|s| s.params.len() == 1 && s.params[0].slot_type == SlotType::Wire)
        .find_map(|s| {
            let src = format!("input cycle: u64\nv := {}(cycle)\n", s.name);
            let k = compile_interpreter(&src, &CompileOptions::default()).ok()?;
            let made = polydat::Kernel::output_type(&k, "v")?;
            (made == ty && k.program().is_deterministic()).then(|| Step {
                node: s.name.to_string(),
                converts: false,
            })
        })
}

/// The shortest chain from `u64` to each type the table reaches, which
/// is how a program makes a value of that type out of `cycle`. Breadth
/// first, in table order, so the chain is stable. A type whose values
/// are text no number is starts from its seed ([`text_seeds`]). A type no conversion
/// reaches is started from a seed ([`seed_for`]) and the search goes on
/// from there, so the conversions out of it are fuzzed too.
fn paths_from_u64(table: &[Conversion]) -> HashMap<PortType, Vec<Step>> {
    let mut paths: HashMap<PortType, Vec<Step>> = HashMap::new();
    paths.insert(PortType::U64, Vec::new());
    let mut queue = VecDeque::from([PortType::U64]);
    for (ty, seed) in text_seeds() {
        paths.insert(ty, vec![seed]);
        queue.push_back(ty);
    }
    grow(table, &mut paths, &mut queue);
    for &ty in PortType::ALL {
        if !paths.contains_key(&ty)
            && let Some(seed) = seed_for(ty)
        {
            paths.insert(ty, vec![seed]);
            queue.push_back(ty);
            grow(table, &mut paths, &mut queue);
        }
    }
    paths
}

fn grow(
    table: &[Conversion],
    paths: &mut HashMap<PortType, Vec<Step>>,
    queue: &mut VecDeque<PortType>,
) {
    while let Some(t) = queue.pop_front() {
        for c in table.iter().filter(|c| c.from == t) {
            if !paths.contains_key(&c.to) {
                let mut p = paths[&t].clone();
                p.push(c.into());
                paths.insert(c.to, p);
                queue.push_back(c.to);
            }
        }
    }
}

/// A program that applies `chain` to `cycle` in order and reads the
/// last value, and every value on the way so a wrong intermediate is
/// seen where it happens.
fn program(chain: &[Step]) -> String {
    let mut src = String::from("input cycle: u64\n");
    let mut prev = "cycle".to_string();
    for (i, c) in chain.iter().enumerate() {
        src.push_str(&format!("v{i} := {}\n", c.call(&prev)));
        prev = format!("v{i}");
    }
    src
}

/// Inputs where conversions break: zero, one, the narrow maxima and
/// their successors, the edges of the signed types, the f32 and f64
/// exact-integer windows, and the top of the range.
const EDGES: &[u64] = &[
    0,
    1,
    127,
    128,
    255,
    256,
    32_767,
    32_768,
    65_535,
    65_536,
    2_147_483_647,
    2_147_483_648,
    4_294_967_295,
    4_294_967_296,
    (1 << 24) + 1,
    (1 << 53) + 1,
    i64::MAX as u64,
    1 << 63,
    u64::MAX,
];

fn engines() -> [Engine; 6] {
    [
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::Auto),
        Engine::PureNative(Provenance::Raw),
    ]
}

type Read = Result<Vec<Value>, String>;

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

fn read(k: &mut dyn polydat::Kernel, names: &[String], c: u64) -> Read {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        k.put_coordinates(&[c]);
        names.iter().map(|n| k.pull(n)).collect::<Vec<_>>()
    }))
    .map_err(payload_text)
}

/// `NaN != NaN`: equally undefined on both sides is agreement.
fn agree(a: &[Value], b: &[Value]) -> bool {
    a == b || format!("{a:?}") == format!("{b:?}")
}

/// Every disagreement between an engine and the node bodies over
/// `src` at `inputs`, one line each. An `Err` from the oracle's compile
/// is returned as the finding it is: every table entry must be
/// callable by the name the table gives it, or it cannot be fuzzed.
///
/// Each kernel reads every input, across the ones its conversions
/// refuse: a failed pull leaves a kernel usable (engines.md §3.5), so
/// a kernel is never rebuilt after one, and an engine that kept a
/// failure's debris into the next round disagrees here.
fn disagreements(src: &str, inputs: &[u64]) -> Vec<String> {
    // A trap in native code ends the process, not the test, and names
    // nothing; `FUZZ_TRACE` names each program before it runs.
    if std::env::var_os("FUZZ_TRACE").is_some() {
        eprintln!("fuzz_conversions:\n{src}");
    }
    let build = |e: Engine| compile(src, &CompileOptions::default().engine(e));
    let mut oracle = match build(Engine::Interpreter(JitMode::Off)) {
        Ok(k) => k,
        Err(e) => return vec![format!("the interpreter does not compile it: {e}")],
    };
    let names: Vec<String> = oracle
        .output_names()
        .iter()
        .map(|s| s.to_string())
        .collect();
    let want: Vec<Read> = inputs
        .iter()
        .map(|&c| read(oracle.as_mut(), &names, c))
        .collect();

    // Pure native carries no `None` (engines.md §3.3 and §8): its
    // refusal of one is accepted only in a program one of whose outputs
    // the oracle answers `None`, and only on pure native.
    let may_be_none = want.iter().any(|r| {
        r.as_ref()
            .is_ok_and(|v| v.iter().any(|x| matches!(x, Value::None)))
    });
    let mut out = Vec::new();
    for engine in engines() {
        let mut k = match build(engine) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => {
                out.push(format!("{engine}: does not build: {e}"));
                continue;
            }
        };
        for (i, &c) in inputs.iter().enumerate() {
            let got = read(k.as_mut(), &names, c);
            match (&want[i], &got) {
                (Ok(a), Ok(b)) if agree(a, b) => {}
                (Err(_), Err(_)) => {}
                (_, Err(e))
                    if may_be_none
                        && matches!(engine, Engine::PureNative(_))
                        && e.contains("cannot carry a `None`") => {}
                (a, b) => out.push(format!(
                    "at cycle={c} on {engine}:\n      interpreter: {a:?}\n      {engine}: {b:?}"
                )),
            }
        }
    }
    out
}

/// How the anchor's source value reaches the anchor.
const ENTRIES: &[&str] = &[
    "a computed wire",
    "a declared dyn extern, written the anchor's source type",
    "a declared dyn extern, written one conversion early",
    "a declared dyn extern read as two types",
    "an inferred extern under input_variance Fixed",
    "an inferred extern under input_variance Error",
    "an inferred extern under input_variance Warn, written one conversion early",
    "an inferred extern under input_variance Info, written one conversion early",
    "a declared extern read with no value before it is first written",
];
/// The entry that reads the chain before the first write.
const READ_UNSET_FIRST: usize = 8;

/// Each of `names` pulled at `cycle = c`, a failure in its own slot: a
/// failed pull leaves a kernel usable for the next (engines.md §3.5).
fn pull_each(k: &mut dyn polydat::Kernel, names: &[String], c: u64) -> Vec<Result<Value, String>> {
    k.put_coordinates(&[c]);
    names
        .iter()
        .map(|n| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(n)))
                .map_err(payload_text)
        })
        .collect()
}

/// The chain read through an input (input_variance.md §2 to §5).
///
/// `prefix` makes a value of the anchor's source type `from` out of
/// `cycle`, and `chain` is the anchor and its tail. The chain is built
/// a second time over an extern `d` in place of the prefix's last
/// wire, and the host writes into `d`, at each input, what the prefix
/// computes there: its last value, or under an entry written one
/// conversion early the value before the prefix's last conversion,
/// which the input's converter then has to make itself.
///
/// What every engine reads over `d` is held to one of two references.
/// Where the written value is the wire's own, or one the slot does not
/// take as it is (`Value::satisfies_slot`), so that the converter goes
/// through the conversion table, the reference is what the interpreter
/// reads over the wire, value for value and failure for failure. A
/// value of another type that is a stored form of the slot's type, a
/// `u64` for a narrower integer or for an `f32`'s bit pattern, does not
/// go through the table: the converter passes it on where it fits the
/// type and refuses it where it does not, which is the wire's
/// conversion for some source types and not for others (the wire casts
/// an `f32` to a `u8`, where the converter reads the written `u64` as
/// the number it is). There the reference is the interpreter's own
/// reading over the input, a refusal included: every engine must refuse
/// what the interpreter's converter refuses. Once the host has cleared
/// `d` the chain reads `None`, which pure native refuses to read.
///
/// `d` is declared `dyn`, with `second` as another reader of another
/// type where the entry asks for two, or declared `from` and named to
/// the compiler as inferred: `Fixed` keeps the inferred type, `Error`
/// refuses the build naming `d`, and `Warn` and `Info` convert. Under
/// the last entry `d` is declared `from` and the chain is read once
/// before anything is written, so its first evaluation on each engine
/// is of a `None`, and the values written after must read as they do
/// on a kernel that never read one.
///
/// Returns the findings, one for each way the engines differ from the
/// reference at the first input they do, and whether a value was read
/// over the input.
fn through_an_input(
    prefix: &[Step],
    chain: &[Step],
    from: PortType,
    entry: usize,
    second: Option<&Conversion>,
    inputs: &[u64],
) -> (Vec<String>, bool) {
    let oracle = Engine::Interpreter(JitMode::Off);
    let mut out = Vec::new();

    // The chain over the wire, on the interpreter: every value on the
    // way, so the host has the one to write and the ones to expect.
    let full: Vec<Step> = prefix.iter().chain(chain).cloned().collect();
    let Ok(mut wire) = compile(&program(&full), &CompileOptions::default().engine(oracle)) else {
        // `disagreements` reports a chain the interpreter does not build.
        return (out, false);
    };
    let wire_names: Vec<String> = (0..full.len()).map(|i| format!("v{i}")).collect();

    let declared = if entry <= 3 { "dyn" } else { from.to_keyword() };
    let unset_first = entry == READ_UNSET_FIRST;
    let mut src = format!("input cycle: u64\nextern d: {declared}\n");
    let mut prev = "d".to_string();
    for (i, step) in chain.iter().enumerate() {
        src.push_str(&format!("w{i} := {}\n", step.call(&prev)));
        prev = format!("w{i}");
    }
    let names: Vec<String> = (0..chain.len()).map(|i| format!("w{i}")).collect();
    // The second reader is read on its own: it may fail where the
    // chain does not, a value its type has no conversion from.
    let second_name: Vec<String> = second
        .map(|other| {
            src.push_str(&format!("x0 := {}(d)\n", other.node));
            "x0".to_string()
        })
        .into_iter()
        .collect();
    let about = |what: String| format!("{}: {what}\n    source:\n{src}", ENTRIES[entry]);

    let build = |engine: Engine| {
        let options = CompileOptions::default()
            .engine(engine)
            .input_variance(match entry {
                5 => InputVariance::Error,
                6 => InputVariance::Warn,
                7 => InputVariance::Info,
                _ => InputVariance::Fixed,
            })
            .inferred_externs(if (4..=7).contains(&entry) {
                vec!["d".to_string()]
            } else {
                Vec::new()
            });
        compile(&src, &options.clone().engine(engine))
    };
    let all: Vec<Engine> = std::iter::once(oracle).chain(engines()).collect();

    if entry == 5 {
        // `Error` stops the build and names the open input.
        for engine in all {
            match build(engine) {
                Err(e) if e.to_string().contains("d (inferred") => {}
                Err(e) => out.push(about(format!(
                    "{engine}: refused, and not for the open input `d`: {e}"
                ))),
                Ok(_) => out.push(about(format!("{engine}: built with an open input"))),
            }
        }
        return (out, true);
    }

    // At each input: the value to write, and what the chain reads over
    // the wire where that is the reference. A prefix that ends in a
    // seed has no conversion to leave to the converter.
    let early = matches!(entry, 2 | 6 | 7) && prefix.last().is_some_and(|step| step.converts);
    let cases: Vec<(u64, Value, Option<Read>)> = inputs
        .iter()
        .filter_map(|&c| {
            let each = pull_each(wire.as_mut(), &wire_names, c);
            // The value after `i` steps of the prefix.
            let after = |i: usize| match i {
                0 => Ok(Value::U64(c)),
                i => each[i - 1].clone(),
            };
            let written = after(prefix.len() - usize::from(early)).ok()?;
            let over_wire: Read = each[prefix.len()..].iter().cloned().collect();
            let converted = !early || !written.satisfies_slot(from);
            Some((c, written, converted.then_some(over_wire)))
        })
        .collect();

    let mut effective = false;
    // The interpreter's reading over the input, of the chain and of
    // the second reader: the reference where the wire is none, and the
    // only one a second reader has.
    let mut over_input: Vec<(Read, Read)> = Vec::new();
    // Each way an engine differs from the reference, at the first
    // input it does, with the engines that differ that way.
    let mut differing: Vec<(String, Vec<String>)> = Vec::new();
    for engine in all {
        let mut k = match build(engine) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => {
                out.push(about(format!("{engine}: does not build: {e}")));
                continue;
            }
        };
        let pure = matches!(engine, Engine::PureNative(_));
        // With no value in `d`, `None` passes through the converter
        // and through every conversion after it.
        let reads_none = |k: &mut dyn polydat::Kernel, when: &str| -> Option<String> {
            match read(k, &names, 0) {
                Ok(values) if values.iter().all(|v| matches!(v, Value::None)) => None,
                Err(e) if pure && e.contains("cannot carry a `None`") => None,
                other => Some(about(format!(
                    "{engine}: with `d` {when} the chain must read None: {other:?}"
                ))),
            }
        };
        if unset_first {
            out.extend(reads_none(k.as_mut(), "never written"));
        }
        let mut differs: Option<String> = None;
        for (i, (c, written, over_wire)) in cases.iter().enumerate() {
            if let Err(e) = k.set_input("d", written.clone()) {
                differs.get_or_insert(format!("at cycle={c}, `d` refused {written:?}: {e}"));
                continue;
            }
            let got = read(k.as_mut(), &names, *c);
            let got_second = read(k.as_mut(), &second_name, *c);
            if over_input.len() == i {
                over_input.push((got.clone(), got_second.clone()));
            }
            let same = |a: &Read, b: &Read| match (a, b) {
                (Ok(a), Ok(b)) => agree(a, b),
                (Err(_), Err(_)) => true,
                _ => false,
            };
            // The chain against the wire where the wire is the
            // reference, and against the interpreter's reading over
            // the input elsewhere; the second reader against the
            // interpreter's.
            let (reference, want) = match over_wire {
                Some(want) => ("over the wire", want),
                None => (
                    "over the input on the interpreter with no cones",
                    &over_input[i].0,
                ),
            };
            effective |= matches!((want, &got), (Ok(a), Ok(b)) if agree(a, b));
            let after_unset = if unset_first {
                ", after the chain was read with `d` never written"
            } else {
                ""
            };
            if !same(want, &got) {
                differs.get_or_insert(format!(
                    "at cycle={c}, `d` written {written:?}{after_unset}:\n      \
                     {reference}: {want:?}\n      over the input: {got:?}"
                ));
            } else if !same(&over_input[i].1, &got_second) {
                differs.get_or_insert(format!(
                    "at cycle={c}, `d` written {written:?}, the second reader:\n      on the \
                     interpreter with no cones: {:?}\n      here: {got_second:?}",
                    over_input[i].1
                ));
            }
        }
        if let Some(how) = differs {
            match differing.iter_mut().find(|(known, _)| *known == how) {
                Some((_, engines)) => engines.push(engine.to_string()),
                None => differing.push((how, vec![engine.to_string()])),
            }
        }
        // The host clears `d`, and the chain reads `None` again.
        if !unset_first {
            match k.set_input("d", Value::None) {
                Ok(()) => out.extend(reads_none(k.as_mut(), "cleared")),
                Err(e) => out.push(about(format!("{engine}: `d` refused None: {e}"))),
            }
        }
    }
    out.extend(
        differing
            .into_iter()
            .map(|(how, engines)| about(format!("on {}, {how}", engines.join(", ")))),
    );
    (out, effective)
}

/// A conversion out of another type than `anchor`'s source, as a
/// second reader of one input, drawn by `rng`.
fn second_reader<'a>(
    table: &'a [Conversion],
    anchor: &Conversion,
    rng: &mut Rng,
) -> Option<&'a Conversion> {
    let others: Vec<&Conversion> = table.iter().filter(|c| c.from != anchor.from).collect();
    (!others.is_empty()).then(|| others[rng.below(others.len())])
}

fn report(findings: Vec<String>, what: &str) {
    const SHOWN: usize = 40;
    assert!(
        findings.is_empty(),
        "{} {what} disagree across engines (first {SHOWN} shown):\n\n{}",
        findings.len(),
        findings
            .into_iter()
            .take(SHOWN)
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// How many tests the exhaustive pass is dealt into. Each program
/// compiles on seven engines, two of them through Cranelift, so in one
/// piece the pass would be the suite's long pole; in shards the runner
/// spreads it over its threads.
const SHARDS: usize = 6;

/// Each conversion the table admits, once, from a value of its source
/// type made by the table's own path from `u64`, at every edge input,
/// on every engine. `shard` of [`SHARDS`] takes every `SHARDS`th entry.
fn every_conversion_agrees_on_every_engine(shard: usize) {
    let table = table();
    assert!(
        table.len() > 300,
        "the conversion table has only {} entries; is the assembler's table reachable?",
        table.len()
    );
    let paths = paths_from_u64(&table);
    let mut findings = Vec::new();
    let mut unreached = Vec::new();
    for c in table.iter().skip(shard).step_by(SHARDS) {
        let Some(prefix) = paths.get(&c.from) else {
            unreached.push(format!("{:?}", c.from));
            continue;
        };
        let mut chain = prefix.clone();
        chain.push(c.into());
        let src = program(&chain);
        for d in disagreements(&src, EDGES) {
            findings.push(format!(
                "{} ({:?} -> {:?}, {}): {d}\n    source:\n{src}",
                c.node,
                c.from,
                c.to,
                if c.auto { "auto" } else { "boundary" }
            ));
        }
    }
    unreached.sort();
    unreached.dedup();
    // Only a type no conversion from `u64` reaches is skipped, and the
    // table says which: `Ext` and `Handle` are host types.
    for t in &unreached {
        assert!(
            t == "Ext" || t == "Handle",
            "no chain of conversions reaches {t} from u64, so its conversions go unfuzzed"
        );
    }
    report(findings, "conversions");
}

macro_rules! conversion_shards {
    ($($name:ident = $shard:expr),* $(,)?) => {$(
        #[test]
        fn $name() {
            every_conversion_agrees_on_every_engine($shard);
        }
    )*};
}

conversion_shards!(
    every_conversion_agrees_0 = 0,
    every_conversion_agrees_1 = 1,
    every_conversion_agrees_2 = 2,
    every_conversion_agrees_3 = 3,
    every_conversion_agrees_4 = 4,
    every_conversion_agrees_5 = 5,
);

/// A splitmix64 stream: the seed decorrelates by the golden-ratio
/// multiply, so adjacent seeds give independent runs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// A value of random magnitude: uniform draws are almost all huge,
    /// and the interesting edges are spread over every bit width.
    fn input(&mut self) -> u64 {
        let v = self.next();
        v >> self.below(64)
    }
}

/// `iterations` seeded chains at the edges and eight random inputs.
/// Each starts from `u64` or, one time in two, from the path to a
/// random reachable type (so the walks begin in the register views as
/// often as anywhere), then takes two to six random steps.
fn chain_pass(seed: u64, iterations: usize) -> Vec<String> {
    let table = table();
    let paths = paths_from_u64(&table);
    let mut starts: Vec<PortType> = paths.keys().copied().collect();
    // `HashMap` order is not stable across runs; the walk must be.
    starts.sort_by_key(|t| format!("{t:?}"));
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut findings = Vec::new();
    for i in 0..iterations {
        let steps = 2 + rng.below(5);
        let mut at = if rng.below(2) == 0 {
            PortType::U64
        } else {
            starts[rng.below(starts.len())]
        };
        let prefix: Vec<Step> = paths[&at].clone();
        let mut chain = prefix.clone();
        let mut anchor: Option<&Conversion> = None;
        for _ in 0..steps {
            let next: Vec<&Conversion> = table.iter().filter(|c| c.from == at).collect();
            if next.is_empty() {
                break;
            }
            let c = next[rng.below(next.len())];
            anchor.get_or_insert(c);
            at = c.to;
            chain.push(c.into());
        }
        let mut inputs = EDGES.to_vec();
        inputs.extend((0..8).map(|_| rng.input()));
        let src = program(&chain);
        // Every third chain again through an input, the entries in turn.
        if i % 3 == 0
            && let Some(anchor) = anchor
        {
            let entry = 1 + (i / 3) % (ENTRIES.len() - 1);
            // Drawn apart from the walk, so a seed walks the chains it
            // always walked.
            let second = (entry == 3)
                .then(|| second_reader(&table, anchor, &mut Rng(seed ^ i as u64)))
                .flatten();
            let (found, _) = through_an_input(
                &prefix,
                &chain[prefix.len()..],
                anchor.from,
                entry,
                second,
                &inputs,
            );
            findings.extend(found.into_iter().map(|d| {
                format!(
                    "[seed {seed:#x}] chain {i}: {d}    reproduce: FUZZ_SEED={seed} \
                     FUZZ_ITERATIONS={} cargo test --test suite \
                     fuzz_conversions::random_conversion_chains",
                    i + 1
                )
            }));
        }
        for d in disagreements(&src, &inputs) {
            findings.push(format!(
                "[seed {seed:#x}] chain {i}: {d}\n    source:\n{src}    reproduce: \
                 FUZZ_SEED={seed} FUZZ_ITERATIONS={} cargo test --test suite \
                 fuzz_conversions::random_conversion_chains",
                i + 1
            ));
        }
    }
    findings
}

#[test]
fn random_conversion_chains_agree_on_every_engine() {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xC0DE_CAFEu64);
    let iterations = std::env::var("FUZZ_ITERATIONS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    report(chain_pass(seed, iterations), "conversion chains");
}

/// Every engine in every provenance mode, the interpreter with cones
/// off, automatic and forced. A mode an engine does not have is refused
/// at the build.
fn every_engine_and_mode() -> Vec<Engine> {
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
        all.push(Engine::Native(mode));
        all.push(Engine::PureNative(mode));
    }
    all
}

/// A value of each type a chain from `u64` reaches, at every edge input
/// where the table's own path to the type makes one: what a host could
/// hold of that type. In type order, so the walk is stable.
fn samples(paths: &HashMap<PortType, Vec<Step>>) -> Vec<Value> {
    let mut types: Vec<&PortType> = paths.keys().collect();
    types.sort_by_key(|t| format!("{t:?}"));
    let mut out = Vec::new();
    for ty in types {
        let path = &paths[ty];
        if path.is_empty() {
            out.extend(EDGES.iter().map(|&c| Value::U64(c)));
            continue;
        }
        let mut k = compile(
            &program(path),
            &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
        )
        .unwrap_or_else(|e| panic!("the path to {ty:?} does not compile: {e}"));
        let last = vec![format!("v{}", path.len() - 1)];
        for &c in EDGES {
            if let Some(Ok(v)) = pull_each(k.as_mut(), &last, c).pop() {
                out.push(v);
            }
        }
    }
    out
}

/// `convert::to_port` agrees with a converter node on every catalog
/// entry, on every engine (input_variance.md §10).
///
/// For each type the table converts into, an extern `d` of that type is
/// opened (`input_variance: Warn`), so `d` reads its converter's
/// output. Every sample value of every type is written to it: the
/// values the table's own paths make at the edge inputs, which hold
/// each source type and, for the integer carriers, numbers past every
/// narrower type's range. The write is taken as it is. The read is then
/// what `to_port` returns for that value and that type, or fails with
/// the error `to_port` returns, on every engine and in every provenance
/// mode: a pair the catalog has no entry for, an adapter that refuses
/// the value, and a carrier outside the type's range among them.
fn a_converter_agrees_with_to_port(shard: usize) {
    let table = table();
    let paths = paths_from_u64(&table);
    let samples = samples(&paths);
    // The narrow types are held in their carriers, so the values have
    // fewer variants than the paths have types.
    let variants: std::collections::HashSet<PortType> =
        samples.iter().filter_map(Value::port_type).collect();
    assert!(
        samples.len() > 300 && variants.len() >= 15,
        "{} sample values of {} variants: is the table reachable?",
        samples.len(),
        variants.len()
    );
    let mut targets: Vec<PortType> = PortType::ALL
        .iter()
        .copied()
        .filter(|t| table.iter().any(|c| c.to == *t))
        .collect();
    targets.sort_by_key(|t| format!("{t:?}"));
    assert!(
        targets.len() > 20,
        "the table converts into {} types",
        targets.len()
    );
    // A refused conversion is a caught panic; the default hook would
    // print each one.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut findings = Vec::new();
    let mut read = 0usize;
    let mut refused = 0usize;
    for &to in targets.iter().skip(shard).step_by(SHARDS) {
        let src = format!("input cycle: u64\nextern d: {}\n", to.to_keyword());
        let name = vec!["d".to_string()];
        let mut built = 0usize;
        for engine in every_engine_and_mode() {
            let options = CompileOptions::default()
                .engine(engine)
                .input_variance(InputVariance::Warn)
                .inferred_externs(name.clone());
            let mut k = match compile(&src, &options.clone().engine(engine)) {
                Ok(k) => k,
                Err(KernelError::Refused { .. }) => continue,
                Err(e) => {
                    findings.push(format!("{engine}: `d: {to}` does not build: {e}"));
                    continue;
                }
            };
            built += 1;
            let mut differs: Option<String> = None;
            for value in &samples {
                let want = polydat::convert::to_port(value.clone(), to);
                if let Err(e) = k.set_input("d", value.clone()) {
                    differs.get_or_insert(format!("the open input refused {value:?}: {e}"));
                    continue;
                }
                let got = pull_each(k.as_mut(), &name, 0).pop().expect("one output");
                match (&want, &got) {
                    (Ok(a), Ok(b)) if agree(std::slice::from_ref(a), std::slice::from_ref(b)) => {
                        read += 1;
                    }
                    (Err(e), Err(text)) if text.contains(&format!("input 'd': {e}")) => {
                        refused += 1;
                    }
                    _ => {
                        differs.get_or_insert(format!(
                            "written {value:?}:\n      to_port: {want:?}\n      the converter: \
                             {got:?}"
                        ));
                    }
                }
            }
            if let Some(how) = differs {
                findings.push(format!("{engine}: `d: {to}`, {how}"));
            }
        }
        assert!(built >= 6, "`d: {to}` built on {built} engines");
    }
    std::panic::set_hook(hook);
    assert!(
        read > 1000 && refused > 1000,
        "{read} values read and {refused} refused: both must be exercised"
    );
    report(findings, "converters and `to_port`");
}

macro_rules! converter_shards {
    ($($name:ident = $shard:expr),* $(,)?) => {$(
        #[test]
        fn $name() {
            a_converter_agrees_with_to_port($shard);
        }
    )*};
}

converter_shards!(
    a_converter_agrees_with_to_port_0 = 0,
    a_converter_agrees_with_to_port_1 = 1,
    a_converter_agrees_with_to_port_2 = 2,
    a_converter_agrees_with_to_port_3 = 3,
    a_converter_agrees_with_to_port_4 = 4,
    a_converter_agrees_with_to_port_5 = 5,
);

/// The longest walk, in conversions, the superfuzz takes past the
/// anchor; the chain pass above takes two to six steps in all.
const SUPERFUZZ_MAX_TAIL: usize = 5;

/// MANUAL — the chains over every anchor conversion
/// and every depth, by design (the covering set, or with
/// `SUPERFUZZ_MODE=deep` that set and random combinations after it):
///
/// ```text
/// cargo nextest run -p polydat --run-ignored only -E 'test(/conversion_superfuzz/)' --no-capture
/// ```
#[test]
#[ignore = "manual superfuzz — the covering set by default; run with `--run-ignored only`"]
fn conversion_superfuzz() {
    use super::common::superfuzz;
    let base: u64 = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xC0DE_CAFE);
    let seeds = superfuzz::seeds_per_combination();
    let table = table();
    let paths = paths_from_u64(&table);
    // A conversion out of a type no chain reaches (`Ext`, `Handle`,
    // the host types) cannot be given a value to convert.
    let anchors: Vec<&Conversion> = table
        .iter()
        .filter(|c| paths.contains_key(&c.from))
        .collect();
    eprintln!(
        "conversion_superfuzz: {} of {} conversions are reachable from u64 and anchor a chain",
        anchors.len(),
        table.len()
    );
    // Every anchor, tail length and entry is valid beside every other.
    // The three are all the dimensions there are, so covering them three
    // ways would be the whole product (24,732 combinations, about 23
    // minutes of one thread): the covering set takes every pair, the
    // deep tier draws the rest.
    let space = superfuzz::Space::new(
        "conversion_superfuzz",
        &[
            ("conversion", anchors.len()),
            ("tail", SUPERFUZZ_MAX_TAIL + 1),
            ("entry", ENTRIES.len()),
        ],
    )
    .names(
        "conversion",
        anchors
            .iter()
            .map(|c| format!("{} {:?} -> {:?}", c.node, c.from, c.to)),
    )
    .names("entry", ENTRIES)
    .seeded(base);
    superfuzz::cover(space, |c| {
        let v = &c.values;
        let anchor = anchors[v[0]];
        let tail = v[1];
        let entry = v[2];
        let mut findings = Vec::new();
        let mut read_over_input = entry == 0;
        for k in 0..seeds {
            let seed = superfuzz::seed_for(base, c.key, k);
            let mut rng = Rng(seed);
            let prefix = &paths[&anchor.from];
            let mut chain = prefix.clone();
            chain.push(anchor.into());
            let mut at = anchor.to;
            for _ in 0..tail {
                let next: Vec<&Conversion> = table.iter().filter(|c| c.from == at).collect();
                if next.is_empty() {
                    break;
                }
                let c = next[rng.below(next.len())];
                at = c.to;
                chain.push(c.into());
            }
            let mut inputs = EDGES.to_vec();
            inputs.extend((0..8).map(|_| rng.input()));
            let src = program(&chain);
            for d in disagreements(&src, &inputs) {
                findings.push(format!(
                    "{} ({:?} -> {:?}) then {tail} step(s), seed {seed:#x}: {d}\n    \
                         source:\n{src}",
                    anchor.node, anchor.from, anchor.to
                ));
            }
            if entry > 0 {
                let second = (entry == 3)
                    .then(|| second_reader(&table, anchor, &mut rng))
                    .flatten();
                let (found, read) = through_an_input(
                    prefix,
                    &chain[prefix.len()..],
                    anchor.from,
                    entry,
                    second,
                    &inputs,
                );
                read_over_input |= read;
                findings.extend(found.into_iter().map(|d| {
                    format!(
                        "{} ({:?} -> {:?}) then {tail} step(s), seed {seed:#x}: {d}",
                        anchor.node, anchor.from, anchor.to
                    )
                }));
            }
        }
        superfuzz::Outcome {
            violations: findings,
            // The wire's sweep exercises the anchor and the tail
            // whatever the entry; the entry (dimension 2) is
            // exercised when a value was read over the input.
            effective: true,
            idle: if read_over_input { Vec::new() } else { vec![2] },
            checks: vec![ENTRIES[entry]],
        }
    });
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The tile nodes (polytile.md §6, §7.1).
//!
//! The compiler lowers a `tile` statement to one `tile_render` binding
//! over the hole wires: the render node carries each hole's encoding
//! spec and encodes the value at the hole, concatenates static runs
//! with encoded holes, selects branches, and re-runs projection bodies
//! per tuple over a scratch state, using a skeleton it parses once at
//! setup.
//!
//! `tile_encode` encodes one value under one hole's spec. The compiler
//! emitted one per hole until encoding moved into the renderer; it is
//! a library node now, which a program may call by name and nothing
//! generates.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::ast::SlotShape;
use crate::ast::{PortType, Value, ValueRef};
use crate::iteration::comprehension::runtime::{
    IndexedTuples, PredicateKernels, RuntimeTuple, evaluate_indexed, evaluate_indexed_per_cycle,
};
use crate::iteration::comprehension::{Mode, StreamerValue, Validated, validate};
use crate::kernel::interp::Layered;
use crate::kernel::{Kernel, KernelProgram, PolydatKernel, PolydatProgram};
use crate::library::support::float_text;

/// Where a hole sits in a `json` skeleton, which decides its encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HolePosition {
    /// A JSON value position: numbers bare, strings quoted.
    Value,
    /// Inside a JSON string literal: escaped text only.
    InString,
    /// Plain text (text and csv encodings).
    Text,
}

/// The encoder for one hole: what the renderer applies at the hole,
/// and what the `tile_encode` node takes as its spec.
/// Serialized compactly as `encoding|position|type|format|flags`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoleEncoding {
    /// The tile's encoding.
    pub encoding: String,
    /// Where in the output the hole sits: a value, inside a string, or text.
    pub position: HolePosition,
    /// The declared type, if any.
    pub ty: Option<String>,
    /// The format, if any.
    pub format: Option<String>,
    /// Whether the value is emitted without the encoding's escaping. A
    /// `None` writes what it writes when the hole is not raw: `null` at
    /// a JSON value position, nothing elsewhere (polytile.md §4.3).
    pub raw: bool,
    /// Encode as a branch condition: `1` or `0`.
    pub cond: bool,
}

impl HoleEncoding {
    /// The compact spec form, `encoding|position|type|format|flags`.
    pub fn to_spec(&self) -> String {
        let pos = match self.position {
            HolePosition::Value => "value",
            HolePosition::InString => "string",
            HolePosition::Text => "text",
        };
        let mut flags = String::new();
        if self.raw {
            flags.push('r');
        }
        if self.cond {
            flags.push('c');
        }
        format!(
            "{}|{}|{}|{}|{}",
            self.encoding,
            pos,
            self.ty.as_deref().unwrap_or(""),
            self.format.as_deref().unwrap_or(""),
            flags
        )
    }

    /// The encoding a spec names; a missing part takes its default.
    pub fn from_spec(spec: &str) -> Self {
        let mut parts = spec.splitn(5, '|');
        let encoding = parts.next().unwrap_or("text").to_string();
        let position = match parts.next().unwrap_or("text") {
            "value" => HolePosition::Value,
            "string" => HolePosition::InString,
            _ => HolePosition::Text,
        };
        let ty = parts.next().filter(|s| !s.is_empty()).map(str::to_string);
        let format = parts.next().filter(|s| !s.is_empty()).map(str::to_string);
        let flags = parts.next().unwrap_or("");
        HoleEncoding {
            encoding,
            position,
            ty,
            format,
            raw: flags.contains('r'),
            cond: flags.contains('c'),
        }
    }
}

/// Where a hole's encoded text comes from at render time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HoleSource {
    /// The render node's wire input at this index, encoded per `spec`
    /// (a [`HoleEncoding`] spec) as it is rendered.
    Wire {
        /// The input's index among the render node's wires.
        index: usize,
        /// The hole's encoding spec.
        spec: String,
    },
    /// An output of the enclosing projection's body program, encoded
    /// per `spec` as it is rendered.
    Child {
        /// The body program's output.
        name: String,
        /// The hole's encoding spec.
        spec: String,
    },
}

/// One skeleton instruction. Holes are values, encoded at the hole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TileOp {
    /// Text copied as is.
    Static(String),
    /// A hole, already encoded.
    Hole(HoleSource),
    /// A projection: the body rendered once per tuple.
    Repeat {
        /// The comprehension, as a serialized [`StreamerValue`].
        stream: String,
        /// Index into [`TileSpec::children`].
        child: usize,
        /// The separator between tuples.
        sep: String,
        /// The body skeleton.
        body: Vec<TileOp>,
        /// The clauses whose sources compiled to wires of the enclosing
        /// program, a generator call or a placeholder that names a wire
        /// there, each by its position in the comprehension and the
        /// render input that carries its value ([`GeneratorRef`]). At
        /// render the clause reads the input's value, as a `for` source
        /// that names a wire reads the wire.
        #[serde(default)]
        generators: Vec<GeneratorRef>,
        /// The wires of the enclosing program a composed name in the
        /// comprehension's sources reads (`k in {a_{b}}`): its leaves
        /// and every wire the composition can spell, each by its name
        /// and the render input that carries its value ([`ScopeRead`]).
        /// At render the comprehension reads them by name, as a `for`
        /// reads the wires it captures when it opens.
        #[serde(default)]
        reads: Vec<ScopeRead>,
    },
    /// A branch on a condition hole.
    Branch {
        /// The condition, encoded as `1` or `0`.
        cond: HoleSource,
        /// The skeleton when the condition holds.
        then: Vec<TileOp>,
        /// The skeleton otherwise.
        otherwise: Vec<TileOp>,
    },
}

/// A projection clause whose source is a wire of the enclosing program,
/// and the render input that carries the wire's value.
///
/// A clause is named by its position, not by the element it binds: the
/// arms of a union bind the same names, and so may two clauses of one
/// product, so a name does not say which clause reads which wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratorRef {
    /// The clause's ordinal among every clause of the comprehension,
    /// counted from 0 depth first, each node's children in the order
    /// they are written, so the first clause written is 0.
    pub clause: usize,
    /// The render node's input that carries the clause's value.
    pub input: usize,
}

/// A wire of the enclosing program that a projection's comprehension
/// reads by name, and the render input that carries the wire's value.
///
/// A composed name (`{a_{b}}`) is known only once its leaves are read,
/// so the comprehension cannot be rewritten to read an input in its
/// place, as a generator clause is ([`GeneratorRef`]): the render puts
/// each such wire's value in front of the scope the comprehension is
/// evaluated in, under the wire's own name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeRead {
    /// The wire's name in the enclosing program.
    pub name: String,
    /// The render node's input that carries the wire's value.
    pub input: usize,
}

/// Every clause of `c`, at the index that is its ordinal, the position
/// a [`GeneratorRef`] names it by: depth first, each node's children in
/// the order they are written, so the first clause written is 0. The
/// tile lowering and the renderer both count clauses with this walk.
pub(crate) fn clause_ordinals(
    c: &crate::iteration::comprehension::Comprehension,
) -> Vec<&crate::iteration::comprehension::Comprehension> {
    use crate::iteration::comprehension::Comprehension as K;
    fn walk<'a>(c: &'a K, out: &mut Vec<&'a K>) {
        match c {
            K::Clause { .. } => out.push(c),
            K::Cartesian { children } | K::Zip { children, .. } | K::Union { children } => {
                for ch in children {
                    walk(ch, out);
                }
            }
            K::Filter { child, .. } | K::Order { child, .. } => walk(child, out),
        }
    }
    let mut out = Vec::new();
    walk(c, &mut out);
    out
}

/// A projection body: a program compiled once at setup, and the outer
/// wires it imports from the render node's inputs, each with the type
/// its extern declares so the transported text can be re-typed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChildSpec {
    /// The body program's source.
    pub source: String,
    /// `(extern name, render-node input index, port-type keyword)`.
    pub cascade: Vec<(String, usize, String)>,
}

/// The serialized skeleton.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileSpec {
    /// The tile's name.
    pub name: String,
    /// The tile's encoding.
    pub encoding: String,
    /// The skeleton.
    pub ops: Vec<TileOp>,
    /// The projection body programs, by index.
    pub children: Vec<ChildSpec>,
}

impl TileSpec {
    /// The spec as JSON, the form the `tile_render` node's spec argument carries.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("TileSpec serializes")
    }
}

/// One skeleton instruction in its runtime form (polytile.md §6): static
/// runs are interned once at build and copied from the interner, the
/// comprehension of a projection is parsed and validated once, and
/// separators are interned too.
#[derive(Debug)]
enum RtOp {
    /// Copy an interned static run.
    Copy(&'static str),
    /// Encode a value at the hole.
    Hole(RtSource, HoleEncoding),
    Repeat {
        /// The projection's source text, as the skeleton carries it.
        text: String,
        /// The projection's comprehension, each generator clause a
        /// reference to the render input that carries its value
        /// ([`reference_generators`]), validated when the skeleton was
        /// read: the skeleton is serialized, so the validation the tile
        /// lowering did does not travel with it
        /// (comprehension_forms.md §9.6).
        comprehension: Validated,
        /// The comprehension's filters' predicates, kept with their
        /// kernels across renders
        /// ([`PredicateKernels`]).
        predicates: PredicateKernels,
        child: usize,
        sep: &'static str,
        body: Vec<RtOp>,
        /// The render inputs the generator clauses read, by index.
        generators: Vec<usize>,
        /// The wires a composed name reads, each by its name and the
        /// render input that carries it.
        reads: Vec<(String, usize)>,
    },
    Branch {
        cond: RtSource,
        then: Vec<RtOp>,
        otherwise: Vec<RtOp>,
    },
}

/// Where a hole's value comes from at render time.
#[derive(Debug)]
enum RtSource {
    Wire(usize),
    /// A body output and its ordinal among the body's holes, which a
    /// body kernel's entry resolves to an output index once.
    Child(String, usize),
}

fn lower_source(source: &HoleSource) -> (RtSource, HoleEncoding) {
    match source {
        HoleSource::Wire { index, spec } => (RtSource::Wire(*index), HoleEncoding::from_spec(spec)),
        HoleSource::Child { name, spec } => (
            RtSource::Child(name.clone(), 0),
            HoleEncoding::from_spec(spec),
        ),
    }
}

/// Intern every static run and separator of a skeleton and parse and
/// validate every projection stream, once, at construction. A
/// projection whose comprehension validation refuses is the error.
fn lower_ops(ops: &[TileOp]) -> Result<Vec<RtOp>, String> {
    use crate::kernel::StaticInterner;
    ops.iter()
        .map(|op| {
            Ok(match op {
                TileOp::Static(s) => RtOp::Copy(StaticInterner::intern(s)),
                TileOp::Hole(h) => {
                    let (source, enc) = lower_source(h);
                    RtOp::Hole(source, enc)
                }
                TileOp::Repeat {
                    stream,
                    child,
                    sep,
                    body,
                    generators,
                    reads,
                } => {
                    let stream = StreamerValue::from_json(stream);
                    let referenced = reference_generators(&stream.ast, generators)
                        .map_err(|e| format!("projection `for {}`: {e}", stream.text))?;
                    let comprehension = validate(&referenced, Mode::Permissive)
                        .map_err(|e| format!("projection `for {}`: {e}", stream.text))?;
                    RtOp::Repeat {
                        text: stream.text,
                        predicates: PredicateKernels::of(&comprehension),
                        comprehension,
                        child: *child,
                        sep: StaticInterner::intern(sep),
                        body: lower_ops(body)?,
                        generators: generators.iter().map(|g| g.input).collect(),
                        reads: reads.iter().map(|r| (r.name.clone(), r.input)).collect(),
                    }
                }
                TileOp::Branch {
                    cond,
                    then,
                    otherwise,
                } => RtOp::Branch {
                    cond: lower_source(cond).0,
                    then: lower_ops(then)?,
                    otherwise: lower_ops(otherwise)?,
                },
            })
        })
        .collect()
}

/// The runtime form: the spec, compiled body programs, and parsed streams.
pub struct TileProgram {
    /// The serialized skeleton.
    pub spec: TileSpec,
    /// The skeleton with statics interned and streams parsed.
    ops: Vec<RtOp>,
    /// Each projection body, as the one carrier a `for` body uses:
    /// its statements, the settings it compiles under, and its
    /// program per engine, built on first use, so construction compiles
    /// no body for an engine that never renders it.
    pub bodies: Vec<Arc<crate::dsl::traversal::BodySource>>,
    /// The body programs for the interpreter, which construction
    /// needs: the canonical kernels are built over them, and
    /// memoisation runs against those.
    pub children: Vec<Arc<PolydatProgram>>,
    /// One kernel over each body program, the canonical kernel the
    /// comprehension evaluator installs tuple values into.
    canonicals: Vec<Arc<PolydatKernel>>,
    /// Per body, its projection's tuples when the comprehension is the
    /// same every render: it reads no wire of the enclosing program,
    /// through a generator clause or a composed name. Evaluated once at
    /// construction.
    memo: Vec<Option<Arc<[RuntimeTuple]>>>,
    /// Per body, the program a render on each compiled engine runs:
    /// the engine's own, or the interpreter's where the engine refused
    /// the body. An entry is settled by the first render on its engine
    /// and never revisited, so a refused body is compiled for that
    /// engine, and its refusal reported, once.
    rendered: Vec<Mutex<HashMap<crate::Engine, Arc<dyn KernelProgram>>>>,
}

impl std::fmt::Debug for TileProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileProgram")
            .field("spec", &self.spec)
            .field("ops", &self.ops)
            .field("children", &self.children.len())
            .finish_non_exhaustive()
    }
}

/// Give every body hole an ordinal within its body, so a body kernel's
/// entry can resolve the hole's output index once and keep it by
/// position (polytile.md §7.1).
fn number_child_holes(ops: &mut [RtOp]) {
    fn walk(ops: &mut [RtOp], next: &mut usize) {
        for op in ops.iter_mut() {
            match op {
                RtOp::Hole(RtSource::Child(_, k), _) => {
                    *k = *next;
                    *next += 1;
                }
                RtOp::Branch {
                    cond,
                    then,
                    otherwise,
                } => {
                    if let RtSource::Child(_, k) = cond {
                        *k = *next;
                        *next += 1;
                    }
                    walk(then, next);
                    walk(otherwise, next);
                }
                RtOp::Repeat { body, .. } => {
                    let mut inner = 0;
                    walk(body, &mut inner);
                }
                _ => {}
            }
        }
    }
    let mut top = 0;
    walk(ops, &mut top);
}

/// A projection's tuples for one render: the memo's, or the ones the
/// comprehension evaluated to this render, each computed from its
/// position as the render reaches it.
enum Projection<'a> {
    Memo(&'a [RuntimeTuple]),
    Indexed(IndexedTuples),
}

impl Projection<'_> {
    fn len(&self) -> u64 {
        match self {
            Projection::Memo(tuples) => tuples.len() as u64,
            Projection::Indexed(tuples) => tuples.len(),
        }
    }

    /// The tuple at `i`, below [`Self::len`]; an evaluated one is
    /// computed into `buf`.
    fn tuple<'b>(&'b self, i: u64, buf: &'b mut RuntimeTuple) -> &'b RuntimeTuple {
        match self {
            Projection::Memo(tuples) => &tuples[i as usize],
            Projection::Indexed(tuples) => {
                *buf = tuples.get(i).unwrap_or_default();
                buf
            }
        }
    }
}

/// Evaluate every projection whose tuples cannot change between
/// renders, once.
///
/// A comprehension's tuples change between renders only through what it
/// reads from outside itself, and the lowering gives everything it can
/// read from the enclosing program a render input: each clause whose
/// source is an expression over the scope or a placeholder of a wire is
/// a generator, and each wire a composed name reads is a scope read. A
/// predicate's placeholders name only the comprehension's own elements
/// (polytile.md §5.4), and a placeholder that names nothing in the scope
/// reads `None` on every render. A projection with neither generators
/// nor scope reads therefore yields the same tuples on every render,
/// whatever its text holds, a predicate or a `{` in a string included.
fn memoize(
    ops: &[RtOp],
    canonicals: &[Arc<PolydatKernel>],
    memo: &mut [Option<Arc<[RuntimeTuple]>>],
) {
    for op in ops {
        match op {
            RtOp::Repeat {
                comprehension,
                child,
                body,
                generators,
                reads,
                ..
            } => {
                // The memo holds the tuples a render iterates, computed
                // once; an order over a large product computes only
                // its selected tuples.
                if generators.is_empty()
                    && reads.is_empty()
                    && let Ok(tuples) = evaluate_indexed(comprehension, &*canonicals[*child])
                {
                    memo[*child] = Some(tuples.to_vec().into());
                }
                memoize(body, canonicals, memo);
            }
            RtOp::Branch {
                then, otherwise, ..
            } => {
                memoize(then, canonicals, memo);
                memoize(otherwise, canonicals, memo);
            }
            _ => {}
        }
    }
}

impl TileProgram {
    /// A program from a skeleton and the bodies its projections run.
    ///
    /// The compiler's path: it lowered the bodies, so it hands them
    /// over as they are. Each body carries the settings the parent
    /// compiled under, and its program per engine is built when a
    /// render on that engine first asks for it.
    pub fn from_parts(
        spec: TileSpec,
        bodies: Vec<Arc<crate::dsl::traversal::BodySource>>,
    ) -> Result<Self, String> {
        // Construction needs the interpreter's program: the canonical
        // kernel the comprehension evaluator installs tuples into is
        // built over it, and memoisation runs there. Every other
        // engine's is built on the first render that asks for it.
        let mut children: Vec<Arc<PolydatProgram>> = Vec::with_capacity(bodies.len());
        for (i, body) in bodies.iter().enumerate() {
            let program = body
                .program_on(crate::Engine::Interpreter(crate::JitMode::Auto))
                .map_err(|e| format!("projection body {i} failed to compile: {e}"))?;
            children.push(
                program
                    .as_interpreter()
                    .ok_or_else(|| format!("projection body {i} is not an interpreter program"))?,
            );
        }
        let canonicals: Vec<Arc<PolydatKernel>> = children
            .iter()
            .map(|p| Arc::new(PolydatKernel::from_program(p.clone())))
            .collect();
        let mut ops = lower_ops(&spec.ops)?;
        number_child_holes(&mut ops);
        let mut memo = vec![None; children.len()];
        memoize(&ops, &canonicals, &mut memo);
        let rendered = children
            .iter()
            .map(|_| Mutex::new(HashMap::new()))
            .collect();
        Ok(TileProgram {
            spec,
            ops,
            bodies,
            children,
            canonicals,
            memo,
            rendered,
        })
    }

    /// A program from a serialized skeleton, whose projection bodies
    /// are rebuilt from the source text it carries under the default
    /// settings.
    ///
    /// The route for a skeleton that reaches the runtime as text — a
    /// host that stored one, a test that wrote one. The compiler's own
    /// path is [`Self::from_parts`], which hands the bodies over
    /// rather than describing them. A standalone skeleton is a tree of
    /// its own: its bodies share a fresh compile ledger and resource
    /// scope. [`Self::from_json_for`] loads one for a kernel's tree.
    pub fn from_json(json: &str) -> Self {
        Self::from_json_in(
            json,
            crate::kernel::CompileLedger::new(),
            crate::resource::ResourceScope::new(),
        )
    }

    /// A program from a serialized skeleton, loaded for `kernel`, the
    /// kernel that renders it: its projection bodies compile in the
    /// kernel's tree as an inline tile's bodies do, recording their
    /// programs on the kernel's [`CompileLedger`](crate::kernel::CompileLedger)
    /// and reaching the host resources through the kernel's
    /// [`ResourceScope`](crate::resource::ResourceScope)
    /// (polytile.md §7.1).
    pub fn from_json_for(json: &str, kernel: &dyn crate::Kernel) -> Self {
        Self::from_json_in(json, kernel.ledger().clone(), kernel.resources().clone())
    }

    /// A program from a serialized skeleton whose bodies belong to the
    /// tree of `ledger` and `resources`.
    fn from_json_in(
        json: &str,
        ledger: Arc<crate::kernel::CompileLedger>,
        resources: crate::resource::ResourceScope,
    ) -> Self {
        let spec: TileSpec = serde_json::from_str(json)
            .unwrap_or_else(|e| panic!("tile_render: malformed skeleton payload: {e}"));
        let name = spec.name.clone();
        let bodies: Vec<Arc<crate::dsl::traversal::BodySource>> = spec
            .children
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Arc::new(
                    crate::dsl::traversal::BodySource::from_source_in(
                        &c.source,
                        &format!("tile '{name}' :: projection body {i}"),
                        ledger.clone(),
                        resources.clone(),
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "tile '{name}': projection body failed to parse: {e}\n{}",
                            c.source
                        )
                    }),
                )
            })
            .collect();
        Self::from_parts(spec, bodies).unwrap_or_else(|e| panic!("tile '{name}': {e}"))
    }

    /// The body program of projection `child` for a render on
    /// `engine` — the engine the kernel doing the rendering runs on,
    /// which is the rule a `for` body follows (polytile.md §7.2). An
    /// engine that refuses the body falls back to the interpreter's
    /// program and says so once.
    ///
    /// The answer for a body and an engine is decided by the first
    /// render that asks and kept, whichever way it went: the body's
    /// carrier keeps the program it built, and a refusal is kept here
    /// as the interpreter's program standing in for that engine's. The
    /// lock is held across the compile, so renders on several fibers
    /// that reach an unsettled body together compile it once.
    ///
    /// The compile folds nothing: the body's interpreter program, built
    /// with the [`TileProgram`], was the body's one fold, and the
    /// engine's program takes its compile-constant steps' values from
    /// the body's fold record (engines.md §3.1).
    fn body_program_on(&self, child: usize, engine: crate::Engine) -> Arc<dyn KernelProgram> {
        if matches!(engine, crate::Engine::Interpreter(_)) {
            return self.children[child].clone();
        }
        let mut rendered = self.rendered[child]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rendered
            .entry(engine)
            .or_insert_with(|| {
                self.bodies[child].program_on(engine).unwrap_or_else(|e| {
                    crate::library::support::audit::debug(&format!(
                        "tile '{}': projection body {child} renders on the interpreter: {e}",
                        self.spec.name
                    ));
                    self.children[child].clone()
                })
            })
            .clone()
    }

    /// True when any op re-runs a projection body.
    pub fn has_projections(&self) -> bool {
        fn walk(ops: &[RtOp]) -> bool {
            ops.iter().any(|op| match op {
                RtOp::Repeat { .. } => true,
                RtOp::Branch {
                    then, otherwise, ..
                } => walk(then) || walk(otherwise),
                _ => false,
            })
        }
        walk(&self.ops)
    }

    /// Render with the node's wire inputs, the hole values, on the
    /// interpreter, over `bodies`, the rendering state's own kernels
    /// for the projection bodies.
    pub fn render(&self, inputs: &[Value], bodies: &mut BodyKernels) -> String {
        let refs: Vec<ValueRef<'_>> = inputs.iter().map(ValueRef::from).collect();
        let mut out = String::new();
        self.render_into(
            &refs,
            crate::Engine::Interpreter(crate::JitMode::Auto),
            bodies,
            &mut out,
        );
        out
    }

    /// Render into any text sink from borrowed views of the hole
    /// values: a `String` at P1, a step's own scratch in a compiled
    /// closure. Every hole is encoded here, from the view straight into
    /// the sink, and a projection's body runs on `engine`, the engine
    /// of the kernel rendering, in a kernel the rendering state owns
    /// (`bodies`) and reuses across renders.
    pub fn render_into<W: std::fmt::Write>(
        &self,
        inputs: &[ValueRef<'_>],
        engine: crate::Engine,
        bodies: &mut BodyKernels,
        out: &mut W,
    ) {
        self.render_ops(&self.ops, inputs, engine, bodies, None, out);
    }

    fn render_ops<W: std::fmt::Write>(
        &self,
        ops: &[RtOp],
        inputs: &[ValueRef<'_>],
        engine: crate::Engine,
        bodies: &mut BodyKernels,
        mut child: Option<&mut BodyEntry>,
        out: &mut W,
    ) {
        for op in ops {
            match op {
                // `Copy`: a memcpy from the static interner (polytile.md §6,
                // compiled_handles.md §3). The bytes were interned at build.
                RtOp::Copy(s) => out.put(s),
                RtOp::Hole(source, enc) => match source {
                    RtSource::Wire(i) => {
                        encode_ref(inputs.get(*i).copied().unwrap_or(ValueRef::None), enc, out)
                    }
                    RtSource::Child(name, k) => {
                        if let Some(entry) = child.as_deref_mut()
                            && let Some(i) = entry.hole(*k, name)
                        {
                            let v = entry.kernel.pull_at(crate::kernel::SEAL, i);
                            encode_ref(ValueRef::from(&v), enc, out)
                        }
                    }
                },
                RtOp::Branch {
                    cond,
                    then,
                    otherwise,
                } => {
                    let c = self.truthy(cond, inputs, child.as_deref_mut());
                    let branch = if c { then } else { otherwise };
                    self.render_ops(branch, inputs, engine, bodies, child.as_deref_mut(), out);
                }
                RtOp::Repeat {
                    text,
                    comprehension,
                    predicates,
                    child: child_idx,
                    sep,
                    body,
                    generators,
                    reads,
                } => {
                    // The tuples: memoized when the comprehension is the
                    // same every render, otherwise evaluated now with the
                    // same evaluator the `for` construct opens a traversal
                    // with, which applies order strategies, samples
                    // continuous sources, and runs predicates over the
                    // tuple. The scope it reads is the canonical kernel
                    // over the body program with this render's generator
                    // values in front, each under the name its clause
                    // refers to, so a generator's value yields its
                    // elements as a wire a `for` source names does: a
                    // list its items, each the value it is, and anything
                    // else itself. The wires a composed name reads are
                    // in front under their own names, as a `for` holds
                    // the wires it captures when it opens.
                    let memoized = self.memo[*child_idx].clone();
                    let tuples = match &memoized {
                        Some(t) => Projection::Memo(&t[..]),
                        None => {
                            let input =
                                |index: usize| inputs.get(index).map_or(Value::None, |v| owned(*v));
                            let values: Vec<(String, Value)> = generators
                                .iter()
                                .map(|&index| (generator_name(index), input(index)))
                                .chain(
                                    reads
                                        .iter()
                                        .map(|(name, index)| (name.clone(), input(*index))),
                                )
                                .collect();
                            let scope = Layered::new(&values, &*self.canonicals[*child_idx]);
                            Projection::Indexed(
                                evaluate_indexed_per_cycle(comprehension, &scope, predicates).unwrap_or_else(|e| {
                                    panic!(
                                        "tile '{}': projection `for {text}` failed at render: {e}",
                                        self.spec.name
                                    )
                                }),
                            )
                        }
                    };
                    let child_spec = &self.spec.children[*child_idx];
                    // The body runs on the engine the kernel rendering
                    // it runs on, which is the rule a `for` body
                    // already followed. The kernel over its program is
                    // owned by the rendering state and reused across
                    // its renders.
                    let program = self.body_program_on(*child_idx, engine);
                    let mut first = true;
                    let fail = |name: &str, e: crate::kernel::WriteError| -> ! {
                        panic!(
                            "tile '{}': projection body input `{name}`: {e}",
                            self.spec.name
                        )
                    };
                    bodies.with(&program, engine, |entry, bodies| {
                        let mut buf = RuntimeTuple::new();
                        for index in 0..tuples.len() {
                            let tuple = tuples.tuple(index, &mut buf);
                            if !first {
                                out.put(sep);
                            }
                            first = false;
                            {
                                // The body's inputs by index: the names are
                                // resolved on the first tuple and kept.
                                let BodyEntry {
                                    kernel,
                                    elements,
                                    cascade,
                                    ..
                                } = &mut *entry;
                                kernel.put_coordinates(&[index]);
                                let elements = elements.get_or_insert_with(|| {
                                    tuple
                                        .iter()
                                        .map(|(n, _)| kernel.input_index(crate::kernel::SEAL, n))
                                        .collect()
                                });
                                for (k, (name, v)) in tuple.iter().enumerate() {
                                    if let Some(i) = elements.get(k).copied().flatten() {
                                        kernel
                                            .set_input_at(crate::kernel::SEAL, i, v.clone())
                                            .unwrap_or_else(|e| fail(name, e));
                                    }
                                }
                                let cascade = cascade.get_or_insert_with(|| {
                                    child_spec
                                        .cascade
                                        .iter()
                                        .map(|(n, _, _)| kernel.input_index(crate::kernel::SEAL, n))
                                        .collect()
                                });
                                for (k, (name, input_idx, ty)) in
                                    child_spec.cascade.iter().enumerate()
                                {
                                    if let Some(i) = cascade.get(k).copied().flatten()
                                        && let Some(v) = inputs.get(*input_idx)
                                    {
                                        kernel
                                            .set_input_at(
                                                crate::kernel::SEAL,
                                                i,
                                                typed_for(&owned(*v), ty),
                                            )
                                            .unwrap_or_else(|e| fail(name, e));
                                    }
                                }
                                // Each element is a binding of its own, so
                                // the body's consts are evaluated for it,
                                // and a state constant its elements fix
                                // takes their values (polydat_grammar.md
                                // §8).
                                let late = crate::kernel::KernelInternals::late_state(
                                    &**kernel,
                                    crate::kernel::SEAL,
                                )
                                .is_some();
                                if (late || !kernel.const_inits().is_empty())
                                    && let Err(e) = kernel.init()
                                {
                                    panic!("tile '{}': projection body: {e}", self.spec.name);
                                }
                            }
                            self.render_ops(body, inputs, engine, bodies, Some(entry), out);
                        }
                    });
                }
            }
        }
    }

    /// A branch condition's truth, as the `cond` encoding decides it.
    fn truthy(
        &self,
        source: &RtSource,
        inputs: &[ValueRef<'_>],
        child: Option<&mut BodyEntry>,
    ) -> bool {
        match source {
            RtSource::Wire(i) => inputs
                .get(*i)
                .copied()
                .unwrap_or(ValueRef::None)
                .is_truthy(),
            RtSource::Child(name, k) => match child {
                Some(entry) => match entry.hole(*k, name) {
                    Some(i) => entry.kernel.pull_at(crate::kernel::SEAL, i).is_truthy(),
                    None => false,
                },
                None => false,
            },
        }
    }
}

/// A borrowed view as an owned value, for the paths that bind values
/// into a body program or a comprehension.
fn owned(v: ValueRef<'_>) -> Value {
    match v {
        ValueRef::U64(n) => Value::U64(n),
        ValueRef::I64(n) => Value::I64(n),
        ValueRef::F64(f) => Value::F64(f),
        ValueRef::Bool(b) => Value::Bool(b),
        ValueRef::Str(s) => Value::Str(Arc::from(s)),
        ValueRef::Bytes(b) => Value::Bytes(Arc::from(b)),
        ValueRef::Json(j) => Value::Json(Arc::new(j.clone())),
        ValueRef::None => Value::None,
        ValueRef::Other(v) => v.clone(),
    }
}

/// A cascaded value as the body's extern expects it. Values arrive on
/// the render node's inputs as they are, so this is the value itself,
/// but for two cases: text is parsed when a `Str` reaches a non-string
/// extern, and an `f32` or `f16`, which the render node reads as the
/// `f64` it holds, is the bit pattern of the narrow float again for an
/// extern of the parent wire's narrow type, exactly, since the `f64`
/// was widened from it.
fn typed_for(v: &Value, ty: &str) -> Value {
    match (v, PortType::from_keyword(ty)) {
        (Value::Str(_), Some(t)) if t != PortType::Str => retype(v, ty),
        (Value::F64(f), Some(PortType::F32)) => Value::U64(u64::from((*f as f32).to_bits())),
        (Value::F64(f), Some(PortType::F16)) => {
            Value::U64(u64::from(half::f16::from_f64(*f).to_bits()))
        }
        _ => v.clone(),
    }
}

/// The name a projection's comprehension reads the render input at
/// `index` under: no wire, element or body binding has it.
fn generator_name(index: usize) -> String {
    format!("__tile_generator_{index}")
}

/// `c` with each clause `generators` names, a generator call or a
/// placeholder of a wire, reading the render input that carries its
/// value, by [`generator_name`], in place of its source. The source
/// compiled to a wire of the enclosing program, so at render the
/// clause is a reference to that wire's value, and the evaluator reads
/// it as it reads any name a source is (comprehension_forms.md
/// §3.1.2): a list value (a stream, a vector, a JSON array, a partition
/// list, the tokens of a string) yields its items, each the value it
/// is, and any other value yields itself.
///
/// Each clause is found by its ordinal ([`clause_ordinals`]), so two
/// clauses that bind one name, as the arms of a union do, each read
/// their own input. A reference to a clause the comprehension does not
/// have, or to one whose source is not a generator or a placeholder,
/// is a malformed skeleton and the error.
fn reference_generators(
    c: &crate::iteration::comprehension::Comprehension,
    generators: &[GeneratorRef],
) -> Result<crate::iteration::comprehension::Comprehension, String> {
    use crate::iteration::comprehension::Comprehension as K;
    use crate::iteration::comprehension::source::Source;
    let clauses = clause_ordinals(c);
    let mut reads: Vec<(&K, usize)> = Vec::with_capacity(generators.len());
    for g in generators {
        match clauses.get(g.clause) {
            Some(
                clause @ K::Clause {
                    source: Source::Generator { .. } | Source::WorkloadParamList { .. },
                    ..
                },
            ) => reads.push((*clause, g.input)),
            Some(_) => {
                return Err(format!(
                    "the skeleton's generator reads clause {}, whose source is not a wire of the scope",
                    g.clause
                ));
            }
            None => {
                return Err(format!(
                    "the skeleton's generator reads clause {}, and the comprehension has {} clauses",
                    g.clause,
                    clauses.len()
                ));
            }
        }
    }
    fn rebuild(c: &K, reads: &[(&K, usize)]) -> K {
        let each =
            |children: &[K]| -> Vec<K> { children.iter().map(|ch| rebuild(ch, reads)).collect() };
        match c {
            K::Clause {
                name,
                source:
                    Source::Generator {
                        cardinality_hint: count,
                        ..
                    }
                    | Source::WorkloadParamList {
                        len_hint: count, ..
                    },
            } => match reads.iter().find(|(clause, _)| std::ptr::eq(*clause, c)) {
                Some((_, input)) => K::Clause {
                    name: name.clone(),
                    source: Source::Generator {
                        expr: generator_name(*input),
                        cardinality_hint: *count,
                    },
                },
                None => c.clone(),
            },
            K::Clause { .. } => c.clone(),
            K::Cartesian { children } => K::Cartesian {
                children: each(children),
            },
            K::Zip { children, mode } => K::Zip {
                children: each(children),
                mode: *mode,
            },
            K::Union { children } => K::Union {
                children: each(children),
            },
            K::Filter { child, predicate } => K::Filter {
                child: Box::new(rebuild(child, reads)),
                predicate: predicate.clone(),
            },
            K::Order {
                child,
                strategy,
                truncation,
                seed,
            } => K::Order {
                child: Box::new(rebuild(child, reads)),
                strategy: *strategy,
                truncation: *truncation,
                seed: *seed,
            },
        }
    }
    Ok(rebuild(c, &reads))
}

/// Recover a typed value from the display text a cascaded wire arrives
/// as, using the child extern's declared type.
fn retype(v: &Value, ty: &str) -> Value {
    let text = v.to_display_string();
    match PortType::from_keyword(ty) {
        Some(PortType::U64) => text.parse().map(Value::U64).unwrap_or(Value::None),
        Some(PortType::F64) => text.parse().map(Value::F64).unwrap_or(Value::None),
        Some(PortType::Bool) => Value::Bool(matches!(text.trim(), "true" | "1")),
        Some(PortType::Str) | None => Value::Str(text.into()),
        Some(_) => v.clone(),
    }
}

/// A cached body kernel: the program it was created from, the kernel,
/// and the body's names resolved to indices once (polytile.md §7.1), so
/// a tuple is bound and its holes read with no lookup per tuple.
struct BodyEntry {
    program: Arc<dyn KernelProgram>,
    kernel: Box<dyn Kernel>,
    /// The tuple elements' input indices, by position in the tuple;
    /// `None` for an element the body does not declare.
    elements: Option<Vec<Option<usize>>>,
    /// The cascade's input indices, by position in the cascade.
    cascade: Option<Vec<Option<usize>>>,
    /// The body holes' output indices, by ordinal.
    holes: Vec<Option<Option<usize>>>,
    /// The ports a `fold`'s body is read and written through, and how
    /// its rounds run, found once by the fold
    /// ([`BodyKernels::with_indexed`]).
    indices: Option<Box<crate::library::fold::FoldPorts>>,
}

impl BodyEntry {
    /// The output index of body hole `k`, named `name`, resolved once.
    fn hole(&mut self, k: usize, name: &str) -> Option<usize> {
        if self.holes.len() <= k {
            self.holes.resize(k + 1, None);
        }
        if self.holes[k].is_none() {
            self.holes[k] = Some(self.kernel.output_index(crate::kernel::SEAL, name));
        }
        self.holes[k].flatten()
    }
}

/// The kernels one rendering state keeps over its projection bodies:
/// one per body program and engine, created on the first render that
/// reaches the body and reused by every render after, so a projection
/// creates nothing per tuple. A tile render node owns one of these in
/// its scratch (axiom S3): the storage belongs to the state that
/// renders, never to the node, which every state of the program
/// shares. A clone is empty, since a clone of a state is a new state.
#[derive(Default)]
pub struct BodyKernels {
    entries: HashMap<(usize, crate::Engine), BodyEntry>,
    /// Kernels created so far, for the tests.
    created: u64,
}

impl Clone for BodyKernels {
    fn clone(&self) -> Self {
        Self::default()
    }
}

// SAFETY: the kernels are reached only through `&mut self` (`with`),
// which the owning state holds exclusively; every `&self` method
// (`created`, `clone`, `Debug`) reads a count and touches no kernel. A
// set inside a program shared across threads is therefore never used
// from more than one thread, and a state created from that program
// starts with an empty set of its own.
unsafe impl Sync for BodyKernels {}

impl std::fmt::Debug for BodyKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BodyKernels")
            .field("entries", &self.entries.len())
            .field("created", &self.created)
            .finish()
    }
}

/// The engine a body kernel is kept under: the interpreter's body
/// program is one program whatever the enclosing kernel's cone mode.
fn body_engine_key(engine: crate::Engine) -> crate::Engine {
    match engine {
        crate::Engine::Interpreter(_) => crate::Engine::Interpreter(crate::JitMode::Auto),
        other => other,
    }
}

impl BodyKernels {
    /// Kernels this state has created so far.
    pub fn created(&self) -> u64 {
        self.created
    }

    /// The count and a clone, for the unit test of both.
    #[cfg(test)]
    fn clone_for_test(&self) -> (u64, BodyKernels) {
        (self.created, self.clone())
    }

    /// Run `f` over the kernel for `program` on `engine`, created on
    /// first use. The entry is taken out for the call, so a nested
    /// projection's body finds the set free for its own kernels.
    fn with(
        &mut self,
        program: &Arc<dyn KernelProgram>,
        engine: crate::Engine,
        f: impl FnOnce(&mut BodyEntry, &mut BodyKernels),
    ) {
        let engine = body_engine_key(engine);
        // The entry pins its program so the address cannot be reused by
        // a later program while a kernel built for this one is kept.
        let key = (Arc::as_ptr(program) as *const () as usize, engine);
        let mut entry = self
            .entries
            .remove(&key)
            .filter(|e| Arc::ptr_eq(&e.program, program))
            .unwrap_or_else(|| {
                self.created += 1;
                BodyEntry {
                    program: program.clone(),
                    kernel: program.clone().create_uninitialized(),
                    elements: None,
                    cascade: None,
                    holes: Vec::new(),
                    indices: None,
                }
            });
        f(&mut entry, self);
        self.entries.insert(key, entry);
    }

    /// Run `f` over the kernel for `program` on `engine`, created on
    /// first use, and the ports its user resolves on it once and keeps
    /// with it: how a `fold` keeps one body kernel per program and
    /// engine in its state, as a tile render does for each projection.
    pub(crate) fn with_indexed<R>(
        &mut self,
        program: &Arc<dyn KernelProgram>,
        engine: crate::Engine,
        f: impl FnOnce(&mut dyn Kernel, &mut Option<Box<crate::library::fold::FoldPorts>>) -> R,
    ) -> R {
        let mut out = None;
        self.with(program, engine, |entry, _| {
            out = Some(f(&mut *entry.kernel, &mut entry.indices));
        });
        out.expect("the body kernel ran")
    }
}

/// The tile render node's state: its projection bodies' kernels.
pub(crate) mod render_state {
    use super::{BodyKernels, TileRender};
    use crate::ast::{ScratchBuf, ScratchElem, Value};

    pub(crate) fn layout(_node: &TileRender) -> Vec<ScratchElem> {
        vec![ScratchElem::Kernels]
    }

    pub(crate) fn eval(
        node: &TileRender,
        scratch: &mut [ScratchBuf],
        inputs: &[Value],
        outputs: &mut [Value],
    ) {
        let bodies = bodies_of(&mut scratch[0]);
        outputs[0] = Value::Str(node.program.render(inputs, bodies).into());
    }

    /// The body kernel set a scratch entry holds.
    pub(crate) fn bodies_of(entry: &mut ScratchBuf) -> &mut BodyKernels {
        match entry {
            ScratchBuf::Kernels(b) => b,
            other => panic!("a tile render's scratch holds {other:?}, not its body kernels"),
        }
    }
}

/// A text sink that cannot fail: a `String`, or the `BytesSink` over a
/// step's string scratch in the compiled closure. `fmt::Write`'s
/// results are ignored because neither sink reports an error.
pub(crate) trait Sink: std::fmt::Write {
    fn put(&mut self, s: &str) {
        let _ = self.write_str(s);
    }
    fn put_char(&mut self, c: char) {
        let _ = self.write_char(c);
    }
}

impl<W: std::fmt::Write> Sink for W {}

/// Encode one value per a hole's encoding, into any text sink.
pub fn encode<W: std::fmt::Write>(value: &Value, enc: &HoleEncoding, out: &mut W) {
    encode_ref(ValueRef::from(value), enc, out)
}

/// Encode a borrowed view of a value (compiled_handles.md §6): the compiled
/// closure calls this on its slot without owning a `Value`, and a
/// string hole is encoded from its producer's scratch in place.
///
/// A `None` at a JSON value position writes `null`, raw or not, and
/// anywhere else nothing, whatever the hole's declared type and format.
/// A float JSON has no number for (NaN, an infinity) writes `null` at a
/// JSON value position, raw or not and under any format, unless the
/// hole is declared `str` or `bool`, and a float list holding one
/// writes `null` for that element ([`crate::ast::float_json`]); in a
/// text position, inside a JSON string and under the `text` and `csv`
/// encodings, it writes its text (`NaN`, `inf`, `-inf`). Every other
/// value of a raw hole is written as its formatted text, unescaped.
pub fn encode_ref<W: std::fmt::Write>(value: ValueRef<'_>, enc: &HoleEncoding, out: &mut W) {
    if enc.cond {
        out.put_char(if value.is_truthy() { '1' } else { '0' });
        return;
    }
    let ty = enc.ty.as_deref();
    // A number with no format, or a float under a `.N` precision,
    // writes its digits straight into the sink (polytile.md §7.1):
    // digits, a sign, and a point need no escaping in any encoding or
    // position, and a numeric type is written bare in a JSON value
    // position, so the text is the same as the general path's, without
    // the `String` the general path builds. The float writer is
    // byte-identical to `format!` (`support::float_text`, proved by
    // `tests/float_text.rs`).
    if is_numeric_keyword(ty.unwrap_or("u64")) {
        match (enc.format.as_deref(), value) {
            (None, ValueRef::U64(n)) => {
                put_u64(n, out);
                return;
            }
            (None, ValueRef::I64(n)) => {
                if n < 0 {
                    out.put_char('-');
                }
                put_u64(n.unsigned_abs(), out);
                return;
            }
            // A float JSON has no number for is `null` at a JSON value
            // position; the writer asks where the hole stands only for
            // such a float, so a finite one costs what it did.
            // A hole declared `f32` or `f16` reads its wire through the
            // exact widening, so the `f64` holds the narrow float's
            // number exactly and narrowing it back recovers the value,
            // which is written as the shortest text that reads back as
            // it at its own width (type_system.md §3.5).
            (None, ValueRef::F64(f)) if ty == Some("f32") && f.is_finite() => {
                let _ = float_text::write_shortest_f32(f as f32, out);
                return;
            }
            (None, ValueRef::F64(f)) if ty == Some("f16") && f.is_finite() => {
                let _ = float_text::write_shortest_f16(half::f16::from_f64(f), out);
                return;
            }
            (None, ValueRef::F64(f)) => {
                let _ = float_text::write_shortest_or_null(f, || at_json_value(enc), out);
                return;
            }
            (Some(fmt), ValueRef::F64(_) | ValueRef::U64(_)) => {
                if let (Some(prec), Some(f)) = (precision_of(fmt), as_f64(value)) {
                    let _ = float_text::write_fixed_or_null(f, prec, || at_json_value(enc), out);
                    return;
                }
            }
            _ => {}
        }
    }
    // A `None` at a JSON value position is `null`, raw or not, under
    // any declared type and format (polytile.md §4.3): the one place a
    // `None` writes anything. Everywhere else it writes nothing, raw or
    // not, under any declared type and format: a format never applies
    // to `None`, so `${u | 05}` is not `00000` and `${u: bool}` is not
    // `false` for a `u` that has no value.
    if matches!(value, ValueRef::None) {
        if at_json_value(enc) {
            out.put("null");
        }
        return;
    }
    // A float JSON has no number for is `null` at a JSON value position
    // and a float list holding one its JSON array with `null` there, raw
    // or not: the text says so (`formatted_text`), which asks where the
    // hole stands only for a float that is not finite or a float list.
    let text = formatted_text(value, ty, enc.format.as_deref(), || at_json_value(enc));
    if enc.raw {
        out.put(&text);
        return;
    }
    match (enc.encoding.as_str(), enc.position) {
        ("json", HolePosition::InString) => push_json_escaped(&text, out),
        ("json", HolePosition::Value) => {
            let kind = ty.unwrap_or_else(|| value.port_type().map_or("none", |t| t.to_keyword()));
            match (kind, value) {
                ("bool", _) => out.put(if value.is_truthy() { "true" } else { "false" }),
                ("json", ValueRef::Json(j)) => {
                    let _ = write!(out, "{j}");
                }
                // A 128-bit integer is the JSON string of its digits, as
                // its JSON is everywhere (type_system.md §3.5): a JSON
                // number past 2^53 loses digits in many readers.
                ("str" | "string" | "u128" | "i128", _) => {
                    out.put_char('"');
                    push_json_escaped(&text, out);
                    out.put_char('"');
                }
                (k, _) if is_numeric_keyword(k) => out.put(&text),
                // A list's display form is its JSON array, a list of
                // strings' a JSON array of JSON strings: written bare,
                // as a number is, so a list stays a list.
                (k, _) if is_list_keyword(k) => out.put(&text),
                (_, ValueRef::Json(j)) => {
                    let _ = write!(out, "{j}");
                }
                (_, ValueRef::Bool(b)) => out.put(if b { "true" } else { "false" }),
                (_, ValueRef::U64(_)) | (_, ValueRef::F64(_)) => out.put(&text),
                _ => {
                    out.put_char('"');
                    push_json_escaped(&text, out);
                    out.put_char('"');
                }
            }
        }
        ("csv", _) => {
            if text.contains([',', '"', '\n']) {
                out.put_char('"');
                for (i, piece) in text.split('"').enumerate() {
                    if i > 0 {
                        out.put("\"\"");
                    }
                    out.put(piece);
                }
                out.put_char('"');
            } else {
                out.put(&text);
            }
        }
        _ => out.put(&text),
    }
}

/// Whether a hole stands at a JSON value position: a `json` tile's
/// hole outside a string, where a `None` and a float JSON has no number
/// for write `null`.
fn at_json_value(enc: &HoleEncoding) -> bool {
    enc.position == HolePosition::Value && enc.encoding == "json"
}

/// The decimal digits of `n`, written without an allocation.
fn put_u64<W: std::fmt::Write>(mut n: u64, out: &mut W) {
    if n == 0 {
        out.put_char('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    // SAFETY-free: the buffer holds ASCII digits only.
    out.put(std::str::from_utf8(&buf[i..]).expect("ascii digits"));
}

fn is_numeric_keyword(k: &str) -> bool {
    matches!(
        k,
        "u64"
            | "i64"
            | "f64"
            | "f32"
            | "u32"
            | "i32"
            | "u16"
            | "i16"
            | "u8"
            | "i8"
            | "u128"
            | "i128"
            | "f16"
    )
}

/// Whether `k` names a list type: a vector lane or a list of strings.
fn is_list_keyword(k: &str) -> bool {
    // Every list keyword is `vec_<element>`; the prefix keeps the
    // other kinds to one comparison.
    k.starts_with("vec_")
        && matches!(
            PortType::from_keyword(k),
            Some(
                PortType::VecF32
                    | PortType::VecF64
                    | PortType::VecF16
                    | PortType::VecI8
                    | PortType::VecI16
                    | PortType::VecI32
                    | PortType::VecI64
                    | PortType::VecU64
                    | PortType::VecBool
                    | PortType::VecStr
            )
        )
}

/// Display text for a value under an optional printf-style format:
/// `.N` precision for floats, `0N` zero-padded width, `N` width, `>N`
/// and `<N` alignment, `x`/`X` hex for integers.
///
/// Where `json_value` answers true, the hole stands at a JSON value
/// position, and JSON has no NaN or infinity: a float that is one is
/// `null`, which no format applies to, and a float list is its JSON
/// array with `null` for such an element (`ast::float_json`), unless
/// the hole is declared `str` (the text, which the encoding quotes) or
/// `bool` (the truth). `json_value` is asked only for a float that is
/// not finite and for a float list, so a hole of any other kind costs
/// what it did.
fn formatted_text<'a>(
    value: ValueRef<'a>,
    ty: Option<&str>,
    format: Option<&str>,
    json_value: impl Fn() -> bool,
) -> std::borrow::Cow<'a, str> {
    use std::borrow::Cow;
    // A string with no format is borrowed as it is; everything else is
    // owned text. The base text is produced only where a format needs
    // it: a precision or a hex format writes the number once, itself.
    let base = |value: ValueRef<'a>| -> Cow<'a, str> {
        match (ty, value) {
            (Some("bool"), v) => Cow::Owned(v.is_truthy().to_string()),
            // Text quotes nothing: a JSON string in a text position is
            // its text, as a `str` hole is.
            (_, ValueRef::Json(serde_json::Value::String(s))) => Cow::Owned(s.clone()),
            (_, ValueRef::Json(j)) => Cow::Owned(j.to_string()),
            (_, ValueRef::F64(f)) if !f.is_finite() && json_value() && !text_declared(ty) => {
                Cow::Borrowed("null")
            }
            (_, ValueRef::Other(v @ (Value::VecF64(_) | Value::VecF32(_) | Value::VecF16(_))))
                if json_value() && !text_declared(ty) =>
            {
                Cow::Owned(crate::ast::float_list_json_text(v))
            }
            (_, v) => v.display(),
        }
    };
    let Some(fmt) = format else {
        return base(value);
    };
    let fmt = fmt.trim();
    if let Some(prec) = precision_of(fmt) {
        if let Some(f) = as_f64(value) {
            if !f.is_finite() {
                return base(value);
            }
            return Cow::Owned(float_text::fixed_string(f, prec));
        }
        return base(value);
    }
    if fmt == "x" || fmt == "X" {
        if let ValueRef::U64(n) = value {
            return Cow::Owned(if fmt == "x" {
                format!("{n:x}")
            } else {
                format!("{n:X}")
            });
        }
        return base(value);
    }
    let base = base(value);
    // `null` is no number's text, and no width applies to it.
    if matches!(value, ValueRef::F64(f) if !f.is_finite()) && base == "null" {
        return base;
    }
    if let Some(w) = fmt.strip_prefix('0').and_then(|w| w.parse::<usize>().ok()) {
        return Cow::Owned(format!("{base:0>w$}"));
    }
    if let Some(w) = fmt.strip_prefix('>').and_then(|w| w.parse::<usize>().ok()) {
        return Cow::Owned(format!("{base:>w$}"));
    }
    if let Some(w) = fmt.strip_prefix('<').and_then(|w| w.parse::<usize>().ok()) {
        return Cow::Owned(format!("{base:<w$}"));
    }
    if let Ok(w) = fmt.parse::<usize>() {
        return Cow::Owned(format!("{base:>w$}"));
    }
    base
}

/// Whether a hole is declared a string, whose value is written as its
/// text at any position.
fn text_declared(ty: Option<&str>) -> bool {
    matches!(ty, Some("str" | "string"))
}

fn as_f64(v: ValueRef<'_>) -> Option<f64> {
    match v {
        ValueRef::F64(f) => Some(f),
        ValueRef::U64(n) => Some(n as f64),
        _ => None,
    }
}

/// The `N` of a `.N` precision format, after trimming.
fn precision_of(fmt: &str) -> Option<usize> {
    fmt.trim()
        .strip_prefix('.')
        .and_then(|p| p.parse::<usize>().ok())
}

fn push_json_escaped<W: std::fmt::Write>(s: &str, out: &mut W) {
    for c in s.chars() {
        match c {
            '"' => out.put("\\\""),
            '\\' => out.put("\\\\"),
            '\n' => out.put("\\n"),
            '\r' => out.put("\\r"),
            '\t' => out.put("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.put_char(c),
        }
    }
}

/// Encode one value under a hole's spec
/// (`encoding|position|type|format|flags`).
///
/// A library node a program may call. The compiler emitted one of
/// these per hole until encoding moved into the renderer, which
/// encodes each hole where it stands in the skeleton; nothing
/// generates this node now.
#[crate::polydat_node(category = Formatting)]
fn tile_encode(
    value: Value,
    spec: Const<&str>,
    #[poly_const(HoleEncoding::from_spec, from = spec)] enc: &HoleEncoding,
) -> String {
    let mut out = String::new();
    encode(&value, enc, &mut out);
    out
}

/// The closure-tier form of `tile_render` (polytile.md §7.2): every hole
/// value is read from its slot as a borrowed view, by the wire type the
/// kernel fixed, and the document is rendered straight into the step's
/// own string scratch through a `BytesSink`; nothing is decoded into
/// an owned `Value` on the way. A wire of a kind without a view
/// ([`viewed_in_place`]), a two-slot immediate or a vector among them,
/// is read as a value through the typed decoder.
fn tile_render_compiled(
    node: &TileRender,
    wire_types: &[PortType],
    engine: crate::Engine,
) -> crate::ast::CompiledSlotKit {
    // The step's closure owns a count of the tile program, so the
    // program, and the body programs and native code it holds for each
    // engine, live exactly as long as the kit: native code reaches the
    // program only through this closure, and every holder of an entry
    // point into that code holds the kit beside it. Tile programs are
    // not shared through a process-wide table keyed by their bytes
    // (polytile.md §7.1, "Lifetime").
    let program = std::sync::Arc::clone(&node.program);
    // Per wire: its first slot and its type; a kind with a view is
    // viewed in place, and any other is decoded.
    let mut reads: Vec<(usize, PortType)> = Vec::with_capacity(wire_types.len());
    let mut offset = 0usize;
    for &ty in wire_types {
        reads.push((offset, ty));
        offset += ty.slot_width().max(1);
    }
    crate::ast::CompiledSlotKit {
        scratch: vec![
            crate::ast::ScratchElem::Str,
            crate::ast::ScratchElem::Kernels,
        ],
        op: crate::ast::SlotOp::Always(Box::new(
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [crate::ast::ScratchBuf]| {
                // Owned values only for the kinds without a view; they
                // keep their positions, so the views are built once they
                // are all in place.
                let owned_values: Vec<Value> = reads
                    .iter()
                    .filter(|(_, ty)| !viewed_in_place(*ty))
                    .map(|&(offset, ty)| crate::compile::marshal::decode_output(inputs, offset, ty))
                    .collect();
                let mut next_owned = 0usize;
                let refs: Vec<ValueRef<'_>> = reads
                    .iter()
                    .map(|&(offset, ty)| {
                        if !viewed_in_place(ty) {
                            let v = ValueRef::from(&owned_values[next_owned]);
                            next_owned += 1;
                            v
                        } else {
                            // SAFETY: a pair in the buffer was published by
                            // a producer whose storage is alive (S3, S4).
                            unsafe { crate::compile::marshal::arg_ref(ty, &inputs[offset..]) }
                        }
                    })
                    .collect();
                // The document is rendered straight into this step's own
                // scratch (axiom S3). A projection body runs on the
                // engine this kit was built for — the engine of the
                // kernel doing the rendering — which is the rule a
                // `for` body already follows. The closure had no engine
                // to ask until `compiled_slot` was given the one it is
                // building for; before that every compiled kernel
                // rendered its bodies on `Engine::default()`.
                let (text, bodies) = scratch.split_at_mut(1);
                let crate::ast::ScratchBuf::Str(buf) = &mut text[0] else {
                    unreachable!("the render step owns a string entry");
                };
                let bodies = render_state::bodies_of(&mut bodies[0]);
                buf.clear();
                let mut w = BytesSink(buf);
                program.render_into(&refs, engine, bodies, &mut w);
                let (p, l) = scratch[0].ptr_len();
                outputs[0] = p;
                outputs[1] = l;
            },
        )),
    }
}

/// Whether a compiled render reads a wire of type `ty` as a borrowed
/// view of its slots (`marshal::arg_ref`): a one-slot carrier, and the
/// pair of a string, a byte string, or a value the pair names. Every
/// other kind, a two-slot immediate or the pair of a vector, a
/// dataset or a stream, is decoded into the `Value` its type names.
fn viewed_in_place(ty: PortType) -> bool {
    ty.slot_color() == crate::ast::SlotColor::Imm1
        || matches!(
            ty,
            PortType::Str
                | PortType::Bytes
                | PortType::Json
                | PortType::Ext
                | PortType::Handle
                | PortType::Forms
                | PortType::Fragment
                | PortType::AdmittedRows
                | PortType::Dyn
        )
}

/// A text sink over the bytes of a step's string scratch: what a
/// compiled render writes into.
pub(crate) struct BytesSink<'a>(pub(crate) &'a mut Vec<u8>);

impl std::fmt::Write for BytesSink<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Render a compiled tile skeleton over its encoded hole texts.
///
/// The compiler emits this for a `tile` statement and hands it the
/// skeleton it built, projection bodies and all, as a value rather than
/// as text, so construction has no payload to parse and the bodies keep
/// what the compiler knew about them: their source directory, library
/// paths, strict flag, pragmas, and the modules the program had
/// resolved.
#[crate::polydat_node(
    category = Formatting,
    variadic_min = 0,
    compiled_slot = tile_render_compiled,
    state = render_state,
    accepts_none
)]
fn tile_render(
    // The skeleton's projection bodies are programs, compiled with the
    // program that holds the tile (`TileProgram::from_json` compiles each
    // body's `BodySource`); a kernel's initialization compiles nothing.
    #[poly_build(
        "a tile's skeleton, whose projection bodies are programs compiled with the program"
    )]
    program: Const<Arc<TileProgram>>,
    values: &[Value],
) -> String {
    // A render without a state's scratch (a node evaluated on its
    // own): body kernels of the call's own.
    program.render(values, &mut BodyKernels::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rendering state's body kernels are created on the first
    /// render that reaches a projection and reused by every render
    /// after; a clone of the set is a new, empty set.
    #[test]
    fn body_kernels_are_created_once_per_state_and_reused() {
        let src =
            "input cycle: u64\ntile t : text := \"@for k in 0..3 sep \\\",\\\" {${k + cycle}}\"\n";
        let mut k =
            crate::dsl::compile_interpreter(src, &crate::dsl::CompileOptions::default()).unwrap();
        let program = k.program();
        let node = (0..program.node_count())
            .find(|&i| program.node_meta(i).name == "tile_render")
            .expect("the tile's render node");
        let bodies_of = |k: &mut PolydatKernel| match &k.state().core.node_scratch[node][0] {
            crate::ast::ScratchBuf::Kernels(b) => b.clone_for_test(),
            other => panic!("{other:?}"),
        };
        assert_eq!(bodies_of(&mut k).0, 0, "nothing before the first render");
        k.put_coordinates(&[10]);
        assert_eq!(k.pull_ref("t").as_str(), "10,11,12");
        assert_eq!(bodies_of(&mut k).0, 1, "one kernel for the body");
        for c in 0..5u64 {
            k.put_coordinates(&[c]);
            let _ = k.pull_ref("t");
        }
        let (created, clone) = bodies_of(&mut k);
        assert_eq!(created, 1, "reused across renders");
        assert_eq!(clone.created(), 0, "a clone is a new state's empty set");
    }

    /// A projection whose comprehension reads nothing of the enclosing
    /// program has its tuples evaluated once, when the `TileProgram` is
    /// built, whatever its text holds: a predicate's placeholders, an
    /// order, quoted strings, a placeholder that names nothing. One that
    /// reads a wire through a generator clause or a composed name is
    /// evaluated at every render, and renders the tuples of that
    /// render's values.
    #[test]
    fn a_projection_that_reads_no_wire_of_the_scope_is_evaluated_once() {
        let program = |source: &str, generators: Vec<GeneratorRef>, reads: Vec<ScopeRead>| {
            TileProgram::from_json(
                &TileSpec {
                    name: "t".into(),
                    encoding: "text".into(),
                    ops: vec![TileOp::Repeat {
                        stream: StreamerValue::parse_text(source).unwrap().to_json(),
                        child: 0,
                        sep: ",".into(),
                        body: vec![TileOp::Hole(HoleSource::Child {
                            name: "out".into(),
                            spec: "text|text".into(),
                        })],
                        generators,
                        reads,
                    }],
                    children: vec![ChildSpec {
                        source: "input __tuple: u64\nextern k: dyn\nout := k\n".to_string(),
                        cascade: Vec::new(),
                    }],
                }
                .to_json(),
            )
        };
        for source in [
            "k in 0..2000 where {k} > 1996",
            "k in [\"it's\", 'x'] where {k} != \"x\"",
            "k in 0..4 where {k} != 2 order reverse_lex",
            "k in {nowhere}",
        ] {
            let p = program(source, Vec::new(), Vec::new());
            assert!(p.memo[0].is_some(), "`{source}` is evaluated once");
            let once = p.render(&[], &mut BodyKernels::default());
            assert_eq!(p.render(&[], &mut BodyKernels::default()), once, "{source}");
        }
        assert_eq!(
            program("k in 0..2000 where {k} > 1996", Vec::new(), Vec::new())
                .render(&[], &mut BodyKernels::default()),
            "1997,1998,1999"
        );
        // A generator clause reads its render input.
        let generated = program(
            "k in hash_range(cycle, 3)",
            vec![GeneratorRef {
                clause: 0,
                input: 0,
            }],
            Vec::new(),
        );
        assert!(generated.memo[0].is_none());
        for (value, want) in [(Value::U64(4), "4"), (Value::U64(7), "7")] {
            assert_eq!(
                generated.render(&[value], &mut BodyKernels::default()),
                want
            );
        }
        // A composed name reads the wires it spells by name.
        let composed = program(
            "k in {a_{b}}",
            Vec::new(),
            vec![
                ScopeRead {
                    name: "b".into(),
                    input: 0,
                },
                ScopeRead {
                    name: "a_1".into(),
                    input: 1,
                },
                ScopeRead {
                    name: "a_2".into(),
                    input: 2,
                },
            ],
        );
        assert!(composed.memo[0].is_none());
        for (b, want) in [(1, "10"), (2, "20")] {
            let inputs = [Value::U64(b), Value::U64(10), Value::U64(20)];
            assert_eq!(composed.render(&inputs, &mut BodyKernels::default()), want);
        }
    }

    fn enc(
        encoding: &str,
        position: HolePosition,
        ty: Option<&str>,
        format: Option<&str>,
        raw: bool,
    ) -> HoleEncoding {
        HoleEncoding {
            encoding: encoding.into(),
            position,
            ty: ty.map(str::to_string),
            format: format.map(str::to_string),
            raw,
            cond: false,
        }
    }

    #[test]
    fn json_value_and_string_positions_encode_by_type() {
        let mut out = String::new();
        encode(
            &Value::Str("a\"b".into()),
            &enc("json", HolePosition::Value, Some("str"), None, false),
            &mut out,
        );
        assert_eq!(out, "\"a\\\"b\"");
        out.clear();
        encode(
            &Value::U64(7),
            &enc("json", HolePosition::Value, None, None, false),
            &mut out,
        );
        assert_eq!(out, "7");
        out.clear();
        encode(
            &Value::Str("x\ny".into()),
            &enc("json", HolePosition::InString, None, None, false),
            &mut out,
        );
        assert_eq!(out, "x\\ny");
        out.clear();
        encode(
            &Value::F64(2.0 / 3.0),
            &enc("json", HolePosition::Value, None, Some(".2"), false),
            &mut out,
        );
        assert_eq!(out, "0.67");
        out.clear();
        encode(
            &Value::None,
            &enc("json", HolePosition::Value, None, None, false),
            &mut out,
        );
        assert_eq!(out, "null");
    }

    /// A float JSON has no number for writes `null` at a JSON value
    /// position, raw or not, under any format and any numeric declared
    /// type, and a float list holding one writes `null` for it; `-0.0`
    /// and a finite float write their text. A hole declared `str` there
    /// writes the text as a JSON string, and a text position the text.
    #[test]
    fn a_non_finite_float_is_null_at_a_json_value_position() {
        let render = |v: &Value, e: HoleEncoding| {
            let mut out = String::new();
            encode(v, &e, &mut out);
            out
        };
        let value = |ty, format, raw| enc("json", HolePosition::Value, ty, format, raw);
        for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let v = Value::F64(f);
            for ty in [None, Some("f64"), Some("f32"), Some("json")] {
                for format in [None, Some(".2"), Some("05"), Some(">8")] {
                    for raw in [false, true] {
                        assert_eq!(
                            render(&v, value(ty, format, raw)),
                            "null",
                            "{f} {ty:?} {format:?} raw={raw}"
                        );
                    }
                }
            }
            let text = format!("{f:?}");
            assert_eq!(
                render(&v, value(Some("str"), None, false)),
                format!("\"{text}\"")
            );
            assert_eq!(render(&v, value(Some("bool"), None, false)), "true");
            let in_string = enc("json", HolePosition::InString, None, None, false);
            assert_eq!(render(&v, in_string), text);
            for encoding in ["text", "csv"] {
                let e = enc(encoding, HolePosition::Value, None, None, false);
                assert_eq!(render(&v, e), text, "{encoding}");
            }
        }
        assert_eq!(render(&Value::F64(-0.0), value(None, None, false)), "-0.0");
        assert_eq!(render(&Value::F64(1.5), value(None, None, false)), "1.5");
        let list = |v: Vec<f64>| Value::VecF64(crate::ast::SliceArc::from_vec(v));
        let mixed = list(vec![f64::NAN, -0.0, f64::INFINITY, 1.5, f64::NEG_INFINITY]);
        assert_eq!(
            render(&mixed, value(None, None, false)),
            "[null,-0.0,null,1.5,null]"
        );
        assert_eq!(
            render(&mixed, enc("text", HolePosition::Value, None, None, false)),
            "[NaN,-0.0,inf,1.5,-inf]"
        );
        // A narrow float element is written as the shortest text that
        // reads back as it at its own width, as its JSON and a scalar
        // `f32` are (type_system.md §3.5).
        let narrow = Value::VecF32(crate::ast::SliceArc::from_vec(vec![f32::NAN, 0.1]));
        assert_eq!(render(&narrow, value(None, None, false)), "[null,0.1]");
        let half = Value::VecF16(crate::ast::SliceArc::from_vec(vec![
            half::f16::INFINITY,
            half::f16::from_f64(0.5),
        ]));
        assert_eq!(render(&half, value(None, None, false)), "[null,0.5]");
    }

    /// A raw hole that reads `None` writes what an encoded one writes
    /// at its position (polytile.md §4.3): `null` at a JSON value
    /// position under any type and format, and nothing inside a JSON
    /// string or under the `text` and `csv` encodings, whatever its
    /// type and format: no format applies to `None`, so a zero-padded
    /// width writes no zeros, a precision no `0.00`, a width no spaces,
    /// and a `bool` hole no `false`.
    #[test]
    fn a_raw_none_writes_what_an_encoded_none_writes() {
        let positions = [
            ("json", HolePosition::Value, "null"),
            ("json", HolePosition::InString, ""),
            ("text", HolePosition::Text, ""),
            ("csv", HolePosition::Text, ""),
        ];
        let typed = [
            (None, None),
            (Some("str"), None),
            (Some("u64"), Some("x")),
            (None, Some("05")),
            (Some("u64"), Some("05")),
            (None, Some(".2")),
            (Some("f64"), Some(".2")),
            (None, Some(">4")),
            (Some("str"), Some("<4")),
            (None, Some("6")),
            (Some("bool"), None),
        ];
        for (encoding, position, want) in positions {
            for (ty, format) in typed {
                let mut written = [String::new(), String::new()];
                for (raw, out) in [false, true].into_iter().zip(written.iter_mut()) {
                    encode(&Value::None, &enc(encoding, position, ty, format, raw), out);
                }
                assert_eq!(
                    written[1], want,
                    "{encoding} {position:?} {ty:?} {format:?}"
                );
                assert_eq!(
                    written[0], written[1],
                    "{encoding} {position:?} {ty:?} {format:?}"
                );
            }
        }
    }

    /// A generator reference names its clause by position, so the arms
    /// of a union, which bind one name, each read their own input; a
    /// reference to a clause the comprehension does not have, or to
    /// one whose source is no wire, is refused as a malformed skeleton.
    #[test]
    fn a_generator_reads_the_clause_at_its_position() {
        use crate::iteration::comprehension::Comprehension as K;
        use crate::iteration::comprehension::source::Source;
        let c = crate::iteration::comprehension::spec::parse_comprehension_algebra(
            "[ for k in a, for k in 1..3, for k in b ]",
        )
        .unwrap();
        assert_eq!(clause_ordinals(&c).len(), 3);
        let refs = [
            GeneratorRef {
                clause: 0,
                input: 4,
            },
            GeneratorRef {
                clause: 2,
                input: 7,
            },
        ];
        let read: Vec<String> = clause_ordinals(&reference_generators(&c, &refs).unwrap())
            .into_iter()
            .map(|clause| match clause {
                K::Clause {
                    source: Source::Generator { expr, .. },
                    ..
                } => expr.clone(),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(read[0], generator_name(4));
        assert_eq!(read[2], generator_name(7));
        assert!(!read[1].starts_with("__tile_generator"), "{}", read[1]);
        for clause in [1, 3] {
            let refused = reference_generators(&c, &[GeneratorRef { clause, input: 0 }]);
            assert!(refused.is_err(), "clause {clause}: {refused:?}");
        }
        // The reference serializes by position.
        let json = serde_json::to_string(&refs[1]).unwrap();
        assert_eq!(json, "{\"clause\":2,\"input\":7}");
        assert_eq!(
            serde_json::from_str::<GeneratorRef>(&json).unwrap(),
            refs[1]
        );
    }

    /// Every kind a value takes has its truth by one rule (polytile.md
    /// §5.8), and the `cond` encoding and a `bool` hole write it.
    #[test]
    fn every_value_kind_has_one_truth() {
        use crate::ast::{Bits128, SliceArc};
        use serde_json::json;
        let j = |v: serde_json::Value| Value::Json(Arc::new(v));
        let cases: Vec<(Value, bool)> = vec![
            (Value::None, false),
            (Value::Bool(false), false),
            (Value::Bool(true), true),
            (Value::U64(0), false),
            (Value::U64(3), true),
            (Value::I64(0), false),
            (Value::I64(-3), true),
            (Value::F64(0.0), false),
            (Value::F64(-0.0), false),
            (Value::F64(0.25), true),
            (Value::F64(f64::NAN), true),
            (Value::U128(Bits128::from_u128(0)), false),
            (Value::U128(Bits128::from_u128(1 << 70)), true),
            (Value::I128(Bits128::from_i128(0)), false),
            (Value::I128(Bits128::from_i128(-1)), true),
            (Value::Str("".into()), false),
            (Value::Str("0".into()), false),
            (Value::Str("false".into()), false),
            (Value::Str("False".into()), true),
            (Value::Str(" ".into()), true),
            (Value::Bytes(Arc::from(&[][..])), false),
            (Value::Bytes(Arc::from(&[0u8][..])), true),
            (j(json!(null)), false),
            (j(json!(false)), false),
            (j(json!(true)), true),
            (j(json!(0)), false),
            (j(json!(-0.0)), false),
            (j(json!(-2)), true),
            (j(json!(0.5)), true),
            (j(json!("")), false),
            (j(json!("0")), false),
            (j(json!("false")), false),
            (j(json!("x")), true),
            (j(json!([])), false),
            (j(json!([null])), true),
            (j(json!({})), false),
            (j(json!({"k": null})), true),
            (Value::VecF32(SliceArc::from_vec(vec![])), false),
            (Value::VecF32(SliceArc::from_vec(vec![0.0])), true),
            (Value::VecF64(SliceArc::from_vec(vec![])), false),
            (Value::VecF64(SliceArc::from_vec(vec![0.0])), true),
            (Value::VecF16(SliceArc::from_vec(vec![])), false),
            (
                Value::VecF16(SliceArc::from_vec(vec![half::f16::ZERO])),
                true,
            ),
            (Value::VecI8(SliceArc::from_vec(vec![])), false),
            (Value::VecI8(SliceArc::from_vec(vec![0])), true),
            (Value::VecI16(SliceArc::from_vec(vec![])), false),
            (Value::VecI16(SliceArc::from_vec(vec![0])), true),
            (Value::VecI32(SliceArc::from_vec(vec![])), false),
            (Value::VecI32(SliceArc::from_vec(vec![0])), true),
            (Value::VecI64(SliceArc::from_vec(vec![])), false),
            (Value::VecI64(SliceArc::from_vec(vec![0])), true),
            (Value::VecStr(SliceArc::from_vec(vec![])), false),
            (Value::VecStr(SliceArc::from_vec(vec!["".into()])), true),
        ];
        let cond = HoleEncoding::from_spec("text|text|||c");
        let as_bool = HoleEncoding::from_spec("json|value|bool||");
        for (value, truth) in &cases {
            assert_eq!(value.is_truthy(), *truth, "{value:?}");
            // An `Other` view of a kind that has a view of its own
            // answers as that view does.
            assert_eq!(ValueRef::Other(value).is_truthy(), *truth, "{value:?}");
            let mut out = String::new();
            encode(value, &cond, &mut out);
            assert_eq!(out, if *truth { "1" } else { "0" }, "{value:?}");
            if !matches!(value, Value::None) {
                let mut out = String::new();
                encode(value, &as_bool, &mut out);
                assert_eq!(out, truth.to_string(), "{value:?}");
            }
        }
    }

    #[test]
    fn spec_round_trips() {
        let e = enc(
            "json",
            HolePosition::InString,
            Some("u64"),
            Some(".2"),
            true,
        );
        assert_eq!(HoleEncoding::from_spec(&e.to_spec()), e);
        let c = HoleEncoding {
            cond: true,
            ..enc("text", HolePosition::Text, None, None, false)
        };
        assert_eq!(HoleEncoding::from_spec(&c.to_spec()), c);
    }

    #[test]
    fn csv_quotes_when_needed_and_raw_skips_escaping() {
        let mut out = String::new();
        encode(
            &Value::Str("a,b".into()),
            &enc("csv", HolePosition::Text, None, None, false),
            &mut out,
        );
        assert_eq!(out, "\"a,b\"");
        out.clear();
        encode(
            &Value::Str("a\"b".into()),
            &enc("json", HolePosition::Value, None, None, true),
            &mut out,
        );
        assert_eq!(out, "a\"b");
    }

    #[test]
    fn formats_apply_before_encoding() {
        assert_eq!(
            formatted_text(ValueRef::U64(5), None, Some("03"), || false),
            "005"
        );
        assert_eq!(
            formatted_text(ValueRef::U64(255), None, Some("x"), || false),
            "ff"
        );
        assert_eq!(
            formatted_text(ValueRef::Str("ab"), None, Some(">4"), || false),
            "  ab"
        );
        assert_eq!(
            formatted_text(ValueRef::F64(0.295), None, Some(".2"), || false),
            "0.29"
        );
        assert_eq!(
            formatted_text(ValueRef::U64(7), None, Some(" .3 "), || false),
            "7.000"
        );
    }

    /// A float hole's bytes are `format!`'s, on the direct path and on
    /// the general one, in every encoding and position.
    #[test]
    fn float_holes_write_rust_text() {
        let cases: [(f64, Option<&str>, &str); 8] = [
            (100.0, None, "100.0"),
            (0.1, None, "0.1"),
            (5e-5, None, "5e-5"),
            (1e16, None, "1e16"),
            (-0.0, None, "-0.0"),
            (2.0 / 3.0, Some(".2"), "0.67"),
            (0.295, Some(".2"), "0.29"),
            (2.5, Some(".0"), "2"),
        ];
        for (f, fmt, want) in cases {
            for (encoding, position) in [
                ("text", HolePosition::Text),
                ("json", HolePosition::Value),
                ("json", HolePosition::InString),
                ("csv", HolePosition::Text),
            ] {
                for ty in [None, Some("f64")] {
                    let mut out = String::new();
                    encode(
                        &Value::F64(f),
                        &enc(encoding, position, ty, fmt, false),
                        &mut out,
                    );
                    assert_eq!(out, want, "{f:?} {fmt:?} {encoding} {position:?} {ty:?}");
                }
            }
            // A non-numeric declared type takes the general path; the
            // text is the same, quoted where the position quotes.
            let mut out = String::new();
            encode(
                &Value::F64(f),
                &enc("json", HolePosition::Value, Some("str"), fmt, false),
                &mut out,
            );
            assert_eq!(out, format!("\"{want}\""));
        }
    }

    /// A tile's ops say whether rendering it re-runs a projection body
    /// (`TileProgram::has_projections`): a body inside a branch arm
    /// counts, and the answer agrees with the compiled body programs.
    #[test]
    fn a_tile_reports_whether_any_op_re_runs_a_projection() {
        fn wire(index: usize) -> HoleSource {
            HoleSource::Wire {
                index,
                spec: "text|text".into(),
            }
        }
        fn program(ops: Vec<TileOp>, children: Vec<ChildSpec>) -> TileProgram {
            TileProgram::from_json(
                &TileSpec {
                    name: "t".into(),
                    encoding: "text".into(),
                    ops,
                    children,
                }
                .to_json(),
            )
        }
        let body = || ChildSpec {
            source: "input cycle: u64\nextern k: u64\nout := u64_add(k, 0)\n".to_string(),
            cascade: Vec::new(),
        };
        let repeat = |child: usize| TileOp::Repeat {
            stream: StreamerValue::parse_text("k in 0..3").unwrap().to_json(),
            child,
            sep: ",".into(),
            body: vec![TileOp::Hole(HoleSource::Child {
                name: "out".into(),
                spec: "text|text".into(),
            })],
            generators: Vec::new(),
            reads: Vec::new(),
        };

        // Statics, holes, and a branch over them: nothing re-runs.
        let flat = program(
            vec![
                TileOp::Static("a=".into()),
                TileOp::Hole(wire(0)),
                TileOp::Branch {
                    cond: wire(1),
                    then: vec![TileOp::Static("yes".into())],
                    otherwise: vec![TileOp::Hole(wire(0))],
                },
            ],
            Vec::new(),
        );
        assert!(!flat.has_projections());
        assert!(flat.children.is_empty());

        // A projection at the top level.
        let top = program(vec![TileOp::Static("[".into()), repeat(0)], vec![body()]);
        assert!(top.has_projections());
        assert_eq!(top.children.len(), 1);

        // A projection inside a branch arm: the walk recurses, so the
        // arm that holds it is found whichever arm it is.
        for (then, otherwise) in [
            (vec![repeat(0)], vec![TileOp::Static("none".into())]),
            (vec![TileOp::Static("none".into())], vec![repeat(0)]),
        ] {
            let branched = program(
                vec![TileOp::Branch {
                    cond: wire(0),
                    then,
                    otherwise,
                }],
                vec![body()],
            );
            assert!(branched.has_projections());
        }
    }
}

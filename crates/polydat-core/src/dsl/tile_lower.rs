// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering a `tile` statement to a program (polytile.md §6).
//!
//! Each hole becomes a binding of its expression in the enclosing
//! scope (or the wire itself); the render node carries the hole's
//! encoding spec (the tile's encoding, the hole's position, its
//! declared type, its format, and its raw flag) and encodes the value
//! where the hole stands. There is no encoder node: a `tile_encode`
//! per hole is what this emitted before encoding moved into the
//! renderer. Static runs fold into single instructions. Projection
//! bodies lower the same way in a child program; the render node
//! compiles that body once at setup and re-runs it per tuple. The tile
//! itself becomes a `tile_render` call over the hole wires and any
//! wires a body imports.
//!
//! A tile reads the wires of the scope it is written in wherever they
//! are declared (polytile.md §5.3), so the tiles of a statement list
//! are lowered in the order `TileOrder` gives: each once every
//! statement that declares a name it reads has been assembled.

use std::collections::BTreeSet;

use crate::ast::PortType;
use crate::compile::assembly::PolydatAssembler;
use crate::iteration::comprehension::StreamerValue;
use crate::library::tile_render::{
    ChildSpec, HoleEncoding, HolePosition, HoleSource, TileOp, TileSpec,
};

use super::ast::{Expr, ForSource, ForSourceKind, Statement, TileDef, TileOptions, TilePiece};
use super::compile::Compiler;
use super::refs::{ProjectionRef, collect_expr_refs, collect_projection_refs};
use super::tile::render_template;

impl Compiler {
    /// Lower a tile into hole bindings and a `tile_render` binding
    /// named after the tile. Records the tile so the tiles lowered
    /// after it, which are those that read it ([`TileOrder`]), can
    /// splice it.
    pub(super) fn compile_tile(
        &mut self,
        asm: &mut PolydatAssembler,
        tile: &TileDef,
    ) -> Result<(), String> {
        let encoding = tile.encoding.clone().unwrap_or_else(|| "text".to_string());
        let mut lowering = TileLowering {
            tile_name: tile.name.clone(),
            encoding: encoding.clone(),
            options: tile.options.clone(),
            inputs: Vec::new(),
            children: Vec::new(),
            bodies: Vec::new(),
            hole_counter: 0,
            in_string: tile.options.in_string,
            strict: self.strict || tile.options.strict,
            span: tile.span,
        };
        let pieces = self.splice_tiles(&tile.pieces, &tile.name, &tile.encoding, 0)?;
        if encoding == "json" && !tile.options.in_string && !tile.name.starts_with("__") {
            Self::validate_json_skeleton_impl(&tile.name, &pieces)?;
        }
        let ops = lowering.lower_pieces(self, asm, &pieces, None)?;
        let spec = TileSpec {
            name: tile.name.clone(),
            encoding,
            ops,
            children: lowering.children,
        };
        let mut shape = SkeletonShape::default();
        shape.count(&spec.ops);
        self.pending_events
            .push(super::events::CompileEvent::TileCompiled {
                tile: tile.name.clone(),
                encoding: spec.encoding.clone(),
                statics: shape.statics,
                static_bytes: shape.static_bytes,
                holes: shape.holes,
                branches: shape.branches,
                projections: shape.projections,
                bodies: spec.children.iter().map(|c| c.source.clone()).collect(),
            });
        // The skeleton goes to the node as the value it is, not as
        // serialized text, so it keeps everything about a projection
        // body that JSON cannot carry (the source directory, library
        // paths, strict flag, pragmas and resolved modules among
        // them), and node construction has no payload to fail on.
        let bodies = lowering.bodies.clone();
        let program = std::sync::Arc::new(
            crate::library::tile_render::TileProgram::from_parts(spec, bodies)
                .map_err(|e| format!("tile '{}': {e}", tile.name))?,
        );
        let wires: Vec<crate::compile::assembly::WireRef> = lowering
            .inputs
            .iter()
            .map(|name| {
                if self.input_names.contains(name) {
                    crate::compile::assembly::WireRef::input(name)
                } else {
                    crate::compile::assembly::WireRef::node(name)
                }
            })
            .collect();
        let wire_types: Vec<crate::ast::PortType> = lowering
            .inputs
            .iter()
            .map(|n| {
                asm.output_type(n)
                    .or_else(|| asm.input_type(n))
                    .unwrap_or(crate::ast::PortType::Str)
            })
            .collect();
        let mut bindings = self.binding_chain.clone();
        bindings.push(tile.name.clone());
        let ctx = super::factory::BuildContext::new(bindings, self.resources.clone());
        let node = super::factory::build_node(
            &ctx,
            "tile_render",
            &wires,
            &wire_types,
            &[super::factory::ConstArg::Opaque(program)],
        )
        .map_err(|e| format!("tile '{}': {e}", tile.name))?;
        asm.add_node(&tile.name, node, wires);
        // The tile's name joins the binding targets, which the output
        // pass declares in the order they were bound. Registering the
        // output here instead would put the tile ahead of every
        // binding that pass has not reached yet.
        self.all_names.push(tile.name.clone());
        if lowering.inputs.is_empty() {
            // No holes: the tile is a constant, and says so.
            asm.mark_const_output(&tile.name);
            asm.set_output_modifier(&tile.name, super::ast::BindingModifier::CONST);
        }
        self.tiles.push(tile.clone());
        Ok(())
    }

    /// polytile.md §5.2: a `json` skeleton must be valid JSON once every
    /// hole is a placeholder. Every hole stands in as `0`, which is a
    /// value in value position and text inside a string or a key; a
    /// projection body appears once; a branch shows its first arm. A
    /// document that fails to parse is rejected here, with serde's
    /// position, rather than rendering malformed output per cycle.
    /// Author tiles only: the compiler's own body tiles are fragments.
    fn validate_json_skeleton_impl(name: &str, pieces: &[TilePiece]) -> Result<(), String> {
        fn placeholder(pieces: &[TilePiece], out: &mut String) {
            for piece in pieces {
                match piece {
                    TilePiece::Static(s) => out.push_str(s),
                    TilePiece::Hole(_) => out.push('0'),
                    TilePiece::Projection { body, .. } => placeholder(body, out),
                    TilePiece::Branch { then, .. } => placeholder(then, out),
                }
            }
        }
        let mut doc = String::new();
        placeholder(pieces, &mut doc);
        match serde_json::from_str::<serde_json::Value>(&doc) {
            Ok(_) => Ok(()),
            Err(e) => Err(format!(
                "tile '{name}': the json body is not valid JSON once every hole is a placeholder: {e}; \
                 with holes as `0`, one repetition per projection, and each branch's first arm, the skeleton reads: {}",
                doc.trim()
            )),
        }
    }

    /// Replace splice holes, `${name}` where `name` is a tile already
    /// lowered, with that tile's pieces, recursively. A tile is lowered
    /// after every tile it reads ([`TileOrder`]), so the tile a hole
    /// names is found wherever it is written.
    fn splice_tiles(
        &self,
        pieces: &[TilePiece],
        current: &str,
        encoding: &Option<String>,
        depth: usize,
    ) -> Result<Vec<TilePiece>, String> {
        if depth > 16 {
            return Err(format!(
                "tile '{current}': splice nesting too deep; is there a cycle?"
            ));
        }
        let mut out = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match piece {
                TilePiece::Hole(h) => {
                    if let Expr::Ident(name, _) = &h.expr
                        && h.decl_type.is_none()
                        && h.format.is_none()
                        && let Some(other) = self.tiles.iter().rev().find(|t| &t.name == name)
                    {
                        if name == current {
                            return Err(format!("tile '{current}' splices itself"));
                        }
                        // Pieces are spliced only into a tile of the same
                        // encoding, where they mean the same thing. Across
                        // encodings the inner tile is an ordinary wire:
                        // its rendered text enters through the hole and
                        // is encoded (or, with `!`, inlined) as any string.
                        if other.encoding.as_deref().unwrap_or("text")
                            == encoding.as_deref().unwrap_or("text")
                        {
                            out.extend(self.splice_tiles(
                                &other.pieces,
                                name,
                                encoding,
                                depth + 1,
                            )?);
                            continue;
                        }
                    }
                    out.push(piece.clone());
                }
                TilePiece::Projection {
                    source,
                    sep,
                    body,
                    span,
                } => out.push(TilePiece::Projection {
                    source: source.clone(),
                    sep: sep.clone(),
                    body: self.splice_tiles(body, current, encoding, depth + 1)?,
                    span: *span,
                }),
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    span,
                } => out.push(TilePiece::Branch {
                    cond: cond.clone(),
                    then: self.splice_tiles(then, current, encoding, depth + 1)?,
                    otherwise: match otherwise {
                        Some(o) => Some(self.splice_tiles(o, current, encoding, depth + 1)?),
                        None => None,
                    },
                    span: *span,
                }),
                other => out.push(other.clone()),
            }
        }
        Ok(out)
    }
}

/// When each tile of a statement list is lowered (polytile.md §5.3).
///
/// A hole, a branch condition and a projection, source and body, read
/// the wires of the scope the tile is written in, and lowering types
/// each of them from the wire it reads. A tile is therefore lowered
/// once every statement that declares a name it reads has been
/// assembled: where it stands when it reads nothing declared after it,
/// and otherwise after the last such statement. A tile that reads
/// another tile waits for that one, so a splice finds the tile it
/// names wherever that tile is written. Tiles that read each other in
/// a cycle are lowered in statement order, and the wire cycle is
/// reported as any other is.
///
/// The names a tile binds keep the tile's own place among the scope's
/// names, which the output pass declares in order, whenever it is
/// lowered.
pub(super) struct TileOrder {
    /// `slots[i]` holds the statement indices of the tiles lowered
    /// before statement `i` is assembled; the last slot is the end of
    /// the list.
    slots: Vec<Vec<usize>>,
    /// For each tile whose own statement has been reached and which is
    /// not lowered yet: its statement index, and the count of the
    /// scope's names when the statement was reached.
    marks: Vec<(usize, usize)>,
}

impl TileOrder {
    /// The order for `statements`, with `producers` the producers a
    /// projection source may name.
    pub(super) fn of(statements: &[Statement], producers: &[super::traversal::Producer]) -> Self {
        let tiles: Vec<(usize, &TileDef, BTreeSet<String>)> = statements
            .iter()
            .enumerate()
            .filter_map(|(at, stmt)| match stmt {
                Statement::Tile(tile) => {
                    let mut reads = BTreeSet::new();
                    collect_piece_refs(&tile.pieces, producers, &mut reads);
                    Some((at, tile, reads))
                }
                _ => None,
            })
            .collect();
        // The statement after which each tile can be lowered: its own
        // to begin with, then the latest statement that declares a
        // name it reads, and for a tile among those the statement that
        // one waits for, until nothing moves.
        let mut ready: Vec<usize> = tiles.iter().map(|(at, _, _)| *at).collect();
        loop {
            let mut moved = false;
            for (k, (at, _, reads)) in tiles.iter().enumerate() {
                let mut latest = ready[k];
                for (j, stmt) in statements.iter().enumerate() {
                    if j == *at || !reads.iter().any(|name| declares(stmt, name)) {
                        continue;
                    }
                    let when = match tiles.iter().position(|(other, _, _)| *other == j) {
                        Some(other) => ready[other],
                        None => j,
                    };
                    latest = latest.max(when);
                }
                if latest != ready[k] {
                    ready[k] = latest;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        // Within a slot a tile follows the tiles it reads, and
        // statement order decides the rest.
        let mut slots = vec![Vec::new(); statements.len() + 1];
        let mut pending: Vec<usize> = (0..tiles.len()).collect();
        while !pending.is_empty() {
            let pick = pending
                .iter()
                .position(|&k| {
                    !pending
                        .iter()
                        .any(|&other| other != k && tiles[k].2.contains(&tiles[other].1.name))
                })
                .unwrap_or(0);
            let k = pending.remove(pick);
            slots[ready[k] + 1].push(tiles[k].0);
        }
        TileOrder {
            slots,
            marks: Vec::new(),
        }
    }

    /// Record that the tile statement at `at` has been reached with
    /// `names` names bound in the scope so far.
    pub(super) fn reach(&mut self, at: usize, names: usize) {
        self.marks.push((at, names));
    }

    /// Move the names the tile at `at` bound, those from `start` on,
    /// to where the tile's statement stands among `names`.
    fn place(&mut self, at: usize, start: usize, names: &mut Vec<String>) {
        let Some(pos) = self.marks.iter().position(|(tile, _)| *tile == at) else {
            return;
        };
        let (_, mark) = self.marks.remove(pos);
        if mark >= start {
            return;
        }
        let bound = names.split_off(start);
        for (tile, other) in &mut self.marks {
            if *other > mark || (*other == mark && *tile > at) {
                *other += bound.len();
            }
        }
        names.splice(mark..mark, bound);
    }
}

/// Whether `stmt` declares the wire `name`: a binding its targets, an
/// extern and a tile their names, and a cursor its name and the wires
/// its projections flatten to (`rows__partitions`).
fn declares(stmt: &Statement, name: &str) -> bool {
    match stmt {
        Statement::Binding(b) => b.targets.iter().any(|t| t == name),
        Statement::ExternPort(p) => p.name == name,
        Statement::Tile(t) => t.name == name,
        Statement::Cursor(c) => name
            .strip_prefix(c.name.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with("__")),
        Statement::InputDecl(_)
        | Statement::ModuleDef(_)
        | Statement::Pragma { .. }
        | Statement::For(_) => false,
    }
}

impl Compiler {
    /// Lower the tiles of `statements` that `order` places before
    /// statement `slot`, each through `lower`, which a module body
    /// uses to rewrite the tile against its caller first.
    pub(super) fn lower_due_tiles(
        &mut self,
        asm: &mut PolydatAssembler,
        statements: &[Statement],
        order: &mut TileOrder,
        slot: usize,
        lower: &mut dyn FnMut(&mut Compiler, &mut PolydatAssembler, &TileDef) -> Result<(), String>,
    ) -> Result<(), String> {
        for at in std::mem::take(&mut order.slots[slot]) {
            let Statement::Tile(tile) = &statements[at] else {
                continue;
            };
            let start = self.all_names.len();
            lower(self, asm, tile)?;
            order.place(at, start, &mut self.all_names);
        }
        Ok(())
    }
}

/// State for one tile's lowering.
struct TileLowering {
    tile_name: String,
    encoding: String,
    options: TileOptions,
    /// Wire names passed to `tile_render`, in input order.
    inputs: Vec<String>,
    children: Vec<ChildSpec>,
    /// Each projection body as the carrier a `for` body uses, built
    /// here under the parent's settings and handed to the node with
    /// the skeleton rather than re-derived from text at the far end.
    bodies: Vec<std::sync::Arc<super::traversal::BodySource>>,
    hole_counter: usize,
    /// Whether the static text so far leaves a `json` skeleton inside a
    /// string literal.
    in_string: bool,
    /// Reject implicit adapters at holes (polytile.md §4.4).
    strict: bool,
    span: super::lexer::Span,
}

/// How one hole was typed (polytile.md §4): the wire's compile-time type,
/// the declared type if any, the type the encoder sees, and the
/// adapter between them when the declaration asks for one.
struct HoleTyping {
    wire: PortType,
    declared: Option<PortType>,
    effective: PortType,
    adapter: Option<(PortType, PortType)>,
    expectation: &'static str,
}

/// A projection body under construction.
struct BodyContext {
    elements: Vec<(String, PortType)>,
    bindings: Vec<String>,
    /// Outer names the body references: `(name, node input index, type keyword)`.
    cascade: Vec<(String, usize, String)>,
    /// Producers re-bound inside the body program for nested projections.
    producers: Vec<String>,
    counter: usize,
}

impl TileLowering {
    fn lower_pieces(
        &mut self,
        compiler: &mut Compiler,
        asm: &mut PolydatAssembler,
        pieces: &[TilePiece],
        mut body: Option<&mut BodyContext>,
    ) -> Result<Vec<TileOp>, String> {
        let mut ops: Vec<TileOp> = Vec::new();
        let mut static_buf = String::new();
        let flush = |buf: &mut String, ops: &mut Vec<TileOp>| {
            if !buf.is_empty() {
                ops.push(TileOp::Static(std::mem::take(buf)));
            }
        };
        for piece in pieces {
            match piece {
                TilePiece::Static(s) => {
                    self.track_string_state(s);
                    static_buf.push_str(s);
                }
                TilePiece::Hole(h) => {
                    flush(&mut static_buf, &mut ops);
                    let enc = HoleEncoding {
                        encoding: self.encoding.clone(),
                        position: self.position(),
                        ty: h.decl_type.clone(),
                        format: h.format.clone(),
                        raw: h.raw,
                        cond: false,
                    };
                    let source = match body.as_deref_mut() {
                        Some(ctx) => {
                            self.body_hole(compiler, asm, &h.to_text(), &h.expr, enc, ctx)?
                        }
                        None => self.wire_hole(compiler, asm, &h.to_text(), &h.expr, enc)?,
                    };
                    ops.push(TileOp::Hole(source));
                }
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    ..
                } => {
                    flush(&mut static_buf, &mut ops);
                    let enc = HoleEncoding {
                        encoding: self.encoding.clone(),
                        position: HolePosition::Text,
                        ty: None,
                        format: None,
                        raw: true,
                        cond: true,
                    };
                    let text = format!("if {}", super::pprint::pp_expr(cond));
                    let source = match body.as_deref_mut() {
                        Some(ctx) => self.body_hole(compiler, asm, &text, cond, enc, ctx)?,
                        None => self.wire_hole(compiler, asm, &text, cond, enc)?,
                    };
                    let saved = self.in_string;
                    let then_ops = self.lower_pieces(compiler, asm, then, body.as_deref_mut())?;
                    self.in_string = saved;
                    let else_ops = match otherwise {
                        Some(o) => self.lower_pieces(compiler, asm, o, body.as_deref_mut())?,
                        None => Vec::new(),
                    };
                    self.in_string = saved;
                    ops.push(TileOp::Branch {
                        cond: source,
                        then: then_ops,
                        otherwise: else_ops,
                    });
                }
                TilePiece::Projection {
                    source,
                    sep,
                    body: proj_body,
                    ..
                } => {
                    flush(&mut static_buf, &mut ops);
                    if let Some(ctx) = body.as_deref_mut() {
                        let op =
                            self.nested_projection(compiler, asm, source, sep, proj_body, ctx)?;
                        ops.push(op);
                        continue;
                    }
                    // The same resolution the `for` construct uses, so
                    // inline text, bound producers, and derivations
                    // (`base where ... order ...`) all project.
                    let (comprehension, warnings) = super::traversal::resolve_source_with(
                        source,
                        &compiler.producers_seen,
                        compiler.validation_mode(),
                        &compiler.source_scope(),
                    )
                    .map_err(|e| format!("tile '{}': projection: {e}", self.tile_name))?;
                    compiler
                        .pending_events
                        .extend(super::traversal::warning_events(source, &warnings));
                    self.check_bounded(&comprehension, &source.to_text())?;
                    self.check_predicates(&comprehension, &source.to_text())?;
                    let stream = StreamerValue::new(source.to_text(), comprehension.tree().clone())
                        .to_json();
                    let mut probe = |expr: &str| self.generator_type(compiler, asm, expr, None);
                    let reference = |name: &str| self.reference_type(asm, name, None);
                    let elements =
                        super::traversal::element_types(&comprehension, &mut probe, &reference)
                            .map_err(|e| {
                                format!(
                                    "tile '{}': projection `for {}`: {e}",
                                    self.tile_name,
                                    source.to_text()
                                )
                            })?;
                    // Generator-call sources are expressions over the
                    // enclosing scope: each compiles to a wire here and
                    // its value reaches the render node as an input, so
                    // the projection needs no kernel of its own. A
                    // placeholder that is a whole source and names a
                    // wire of the scope reads that wire the same way;
                    // one that names nothing here is left to the
                    // evaluator, which reads it as None.
                    let mut generators = Vec::new();
                    for ScopeClause {
                        element: name,
                        expr: expr_text,
                        placeholder,
                    } in generator_clauses(&comprehension)
                    {
                        if placeholder && scope_wire_type(asm, &expr_text).is_none() {
                            continue;
                        }
                        if expr_text.contains('{') {
                            return Err(format!(
                                "tile '{}': projection `for {}`: generator `{expr_text}` uses a `{{name}}` placeholder; \
                                 in a tile the generator is an expression over the scope's wires, so name the wire directly",
                                self.tile_name,
                                source.to_text()
                            ));
                        }
                        let expr = super::tile::parse_hole_expr(&expr_text).map_err(|e| {
                            format!(
                                "tile '{}': projection `for {}`: generator `{expr_text}`: {e}",
                                self.tile_name,
                                source.to_text()
                            )
                        })?;
                        let wire = self.next_name("g");
                        compiler
                            .compile_binding(asm, std::slice::from_ref(&wire), &expr)
                            .map_err(|e| {
                                format!(
                                    "tile '{}': projection `for {}`: generator `{expr_text}`: {e}",
                                    self.tile_name,
                                    source.to_text()
                                )
                            })?;
                        let idx = self.push_input(wire);
                        generators.push((name, idx));
                    }
                    let mut ctx = BodyContext {
                        elements,
                        bindings: Vec::new(),
                        cascade: Vec::new(),
                        producers: Vec::new(),
                        counter: 0,
                    };
                    let saved = self.in_string;
                    let body_ops = self.lower_pieces(compiler, asm, proj_body, Some(&mut ctx))?;
                    self.in_string = saved;
                    // The body's own input is the tuple index; the
                    // program's `cycle` reaches it as a cascaded extern
                    // like any other outer wire.
                    let mut src = String::from("input __tuple: u64\n");
                    for (name, ty) in &ctx.elements {
                        src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
                    }
                    for (name, _, ty) in &ctx.cascade {
                        src.push_str(&format!("extern {name}: {ty}\n"));
                    }
                    for b in &ctx.bindings {
                        src.push_str(b);
                        src.push('\n');
                    }
                    // The body as the carrier a `for` body uses, under
                    // the settings the parent compiles with: its
                    // source directory and library paths, its strict
                    // flag, its pragmas, and the modules it has
                    // resolved, which a body written as text inside a
                    // JSON payload could not be given. It is compiled
                    // once here, so a bad reference is a compile error
                    // of the enclosing program rather than a failure
                    // inside `tile_render`'s construction, and the
                    // program that compile produced is the one the
                    // renderer uses.
                    let body = compiler
                        .body_source_for(
                            &src,
                            &format!("tile '{}' :: projection body", self.tile_name),
                        )
                        .map_err(|e| format!("tile '{}': projection body: {e}", self.tile_name))?;
                    body.program_on(crate::Engine::Interpreter(crate::JitMode::Auto))
                        .map_err(|e| format!("tile '{}': projection body: {e}", self.tile_name))?;
                    self.bodies.push(std::sync::Arc::new(body));
                    self.children.push(ChildSpec {
                        source: src,
                        cascade: ctx.cascade,
                    });
                    let child = self.children.len() - 1;
                    let default_sep = match self.encoding.as_str() {
                        "json" | "csv" => ",",
                        _ => "",
                    };
                    ops.push(TileOp::Repeat {
                        stream,
                        child,
                        sep: sep.clone().unwrap_or_else(|| default_sep.to_string()),
                        body: body_ops,
                        generators,
                    });
                }
            }
        }
        flush(&mut static_buf, &mut ops);
        Ok(ops)
    }

    /// The compile-time type of a hole expression (polytile.md §4.2): the
    /// same inference every binding gets, with projection elements and
    /// cascaded outer wires resolved from the body context.
    fn infer_type(
        &self,
        compiler: &Compiler,
        asm: &PolydatAssembler,
        expr: &Expr,
        ctx: Option<&BodyContext>,
    ) -> PortType {
        if let Expr::Ident(name, _) = expr
            && let Some(ctx) = ctx
        {
            if let Some((_, t)) = ctx.elements.iter().find(|(n, _)| n == name) {
                return *t;
            }
            if let Some((_, _, t)) = ctx.cascade.iter().find(|(n, _, _)| n == name) {
                return PortType::from_keyword(t).unwrap_or(PortType::U64);
            }
        }
        super::binding::infer_expr_type(expr, asm, &compiler.input_names)
    }

    /// The element type of a generator-call source. In a tile the
    /// generator is an expression over the enclosing scope, so it is
    /// typed by the same inference as a hole; the isolated probe the
    /// `for` construct uses is the fallback when it does not parse.
    fn generator_type(
        &self,
        compiler: &Compiler,
        asm: &PolydatAssembler,
        expr: &str,
        ctx: Option<&BodyContext>,
    ) -> Result<PortType, String> {
        match super::tile::parse_hole_expr(expr) {
            Ok(e) => Ok(self.infer_type(compiler, asm, &e, ctx)),
            Err(_) => compiler.probe_element_type(expr),
        }
    }

    /// The element type of a projection source that is one name of the
    /// scope the projection is written in (for_traversal.md §3.3), as a
    /// `for` statement types the same source: by the wire the name
    /// reads ([`super::traversal::reference_element`]), which inside a
    /// projection body is an element of the enclosing projection or a
    /// wire of the enclosing scope. `None` for a name the scope does
    /// not have, and for a wire whose values are typed by the probe.
    fn reference_type(
        &self,
        asm: &PolydatAssembler,
        name: &str,
        ctx: Option<&BodyContext>,
    ) -> Option<PortType> {
        let enclosing = ctx.and_then(|ctx| {
            ctx.elements
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| *t)
                .or_else(|| {
                    ctx.cascade
                        .iter()
                        .find(|(n, _, _)| n == name)
                        .and_then(|(_, _, t)| PortType::from_keyword(t))
                })
        });
        enclosing
            .or_else(|| scope_wire_type(asm, name))
            .and_then(super::traversal::reference_element)
    }

    /// Type one hole (polytile.md §4): the declared type wins and must be
    /// reachable from the wire type through the assembler's own adapter
    /// catalog; otherwise the wire type stands. Strict mode rejects the
    /// adapter a declaration would need.
    fn type_hole(
        &self,
        text: &str,
        wire: PortType,
        declared: Option<&str>,
        position: HolePosition,
        cond: bool,
    ) -> Result<HoleTyping, String> {
        let tile = &self.tile_name;
        let expectation = if cond {
            "a truth value"
        } else {
            match (self.encoding.as_str(), position) {
                ("json", HolePosition::Value) => "any JSON value",
                ("json", HolePosition::InString) => "text inside a JSON string",
                ("csv", _) => "a CSV field",
                _ => "text",
            }
        };
        if matches!(
            wire,
            PortType::Ext
                | PortType::Handle
                | PortType::Forms
                | PortType::Fragment
                | PortType::AdmittedRows
                | PortType::Reg128
                | PortType::RegI8x16
                | PortType::RegI16x8
                | PortType::RegI32x4
                | PortType::RegI64x2
                | PortType::RegF16x8
                | PortType::RegF32x4
                | PortType::RegF64x2
        ) {
            return Err(format!(
                "tile '{tile}': hole `{text}`: a {} wire has no text form and cannot fill a hole",
                wire.to_keyword()
            ));
        }
        let declared_ty = match declared {
            Some(kw) => Some(
                PortType::from_keyword(kw)
                    .ok_or_else(|| format!("tile '{tile}': hole `{text}`: unknown type '{kw}'"))?,
            ),
            None => None,
        };
        let mut adapter = None;
        if let Some(to) = declared_ty
            && to != wire
        {
            if crate::compile::assembly::auto_adapter(wire, to).is_none() {
                return Err(format!(
                    "tile '{tile}': hole `{text}`: no conversion from the wire type {} to the declared type {}; \
                     write the conversion explicitly in the expression",
                    wire.to_keyword(),
                    to.to_keyword()
                ));
            }
            if self.strict {
                return Err(format!(
                    "tile '{tile}': hole `{text}`: strict mode rejects the implicit {} -> {} adapter the declaration needs; \
                     write the conversion explicitly in the expression",
                    wire.to_keyword(),
                    to.to_keyword()
                ));
            }
            adapter = Some((wire, to));
        }
        Ok(HoleTyping {
            wire,
            declared: declared_ty,
            effective: declared_ty.unwrap_or(wire),
            adapter,
            expectation,
        })
    }

    /// Record how a hole was typed for `explain tiles` (polytile.md §4.4).
    fn record(&self, compiler: &mut Compiler, text: &str, typing: &HoleTyping, enc: &HoleEncoding) {
        let kw = typing.effective.to_keyword();
        let mut encoder = if enc.cond {
            "truth value as 1 or 0".to_string()
        } else if enc.raw {
            "raw text, no escaping".to_string()
        } else {
            match (enc.encoding.as_str(), enc.position) {
                ("json", HolePosition::Value) => match typing.effective {
                    PortType::Str | PortType::Bytes => {
                        "json string, quoted and escaped".to_string()
                    }
                    PortType::Bool => "json boolean".to_string(),
                    PortType::Json => "json value, serialized".to_string(),
                    t if is_numeric(t) => "json number".to_string(),
                    _ => "json string, quoted and escaped".to_string(),
                },
                ("json", HolePosition::InString) => "json escaped text".to_string(),
                ("csv", _) => "csv field, quoted when needed".to_string(),
                _ => "display text".to_string(),
            }
        };
        if let Some(f) = &enc.format {
            encoder.push_str(&format!(", format {f}"));
        }
        compiler
            .pending_events
            .push(super::events::CompileEvent::TileHoleTyped {
                tile: self.tile_name.clone(),
                hole: text.to_string(),
                wire_type: typing.wire.to_keyword().to_string(),
                declared: typing.declared.map(|t| t.to_keyword().to_string()),
                expectation: format!("{} ({kw})", typing.expectation),
                encoder,
                adapter: typing
                    .adapter
                    .map(|(f, t)| format!("{} -> {}", f.to_keyword(), t.to_keyword())),
            });
    }

    /// A hole in the tile's own scope: the expression as a binding of
    /// the enclosing program, `__tile_<name>_hN := expr`, with the
    /// declaration's adapter node between when one is needed; a hole
    /// that names a wire uses the wire itself. The render node takes
    /// the value and encodes it at the hole (polytile.md §7.1).
    fn wire_hole(
        &mut self,
        compiler: &mut Compiler,
        asm: &mut PolydatAssembler,
        text: &str,
        expr: &Expr,
        mut enc: HoleEncoding,
    ) -> Result<HoleSource, String> {
        let wire = self.infer_type(compiler, asm, expr, None);
        let typing = self.type_hole(text, wire, enc.ty.as_deref(), enc.position, enc.cond)?;
        enc.ty = Some(typing.effective.to_keyword().to_string());
        let name = self.next_name("h");
        let err = |e: String| format!("tile '{}': hole `{text}`: {e}", self.tile_name);
        let value = match typing.adapter {
            Some((from, to)) => {
                let vname = format!("{name}_v");
                compiler
                    .compile_binding(asm, std::slice::from_ref(&vname), expr)
                    .map_err(err)?;
                let aname = format!("{name}_a");
                let node = crate::compile::assembly::auto_adapter(from, to)
                    .expect("adapter checked by type_hole");
                asm.add_node(
                    &aname,
                    node,
                    vec![crate::compile::assembly::WireRef::node(&vname)],
                );
                compiler.all_names.push(aname.clone());
                Expr::Ident(aname, self.span)
            }
            None => expr.clone(),
        };
        let input = match &value {
            Expr::Ident(wire, _) if asm.output_type(wire.as_str()).is_some() => wire.clone(),
            _ => {
                compiler
                    .compile_binding(asm, std::slice::from_ref(&name), &value)
                    .map_err(err)?;
                name
            }
        };
        self.record(compiler, text, &typing, &enc);
        let index = self.push_input(input);
        Ok(HoleSource::Wire {
            index,
            spec: enc.to_spec(),
        })
    }

    /// A hole inside a projection body: a binding of the child program
    /// whose value the render node encodes at the hole. Outer names it
    /// references cascade in as render node inputs, typed by the
    /// parent's wire; a projection it reads of a cursor outside the
    /// body (`rows.partitions`) cascades by the wire its levels flatten
    /// to, as it does into a `for` body.
    fn body_hole(
        &mut self,
        compiler: &mut Compiler,
        asm: &mut PolydatAssembler,
        text: &str,
        expr: &Expr,
        mut enc: HoleEncoding,
        ctx: &mut BodyContext,
    ) -> Result<HoleSource, String> {
        let mut refs = BTreeSet::new();
        collect_expr_refs(expr, &mut refs);
        refs.extend(projection_wires(expr));
        for r in refs {
            self.cascade_ref(asm, r, ctx);
        }
        let wire = self.infer_type(compiler, asm, expr, Some(ctx));
        let typing = self.type_hole(text, wire, enc.ty.as_deref(), enc.position, enc.cond)?;
        enc.ty = Some(typing.effective.to_keyword().to_string());
        let value = match typing.adapter {
            // The child is source text, so the adapter is the `as`
            // fusion, which inserts the same catalog adapter the parent
            // scope would.
            Some((_, to)) => Expr::Cast(Box::new(expr.clone()), to, self.span),
            None => expr.clone(),
        };
        let name = format!("__b{}", ctx.counter);
        ctx.counter += 1;
        ctx.bindings
            .push(format!("{name} := {}", super::pprint::pp_expr(&value)));
        self.record(compiler, text, &typing, &enc);
        Ok(HoleSource::Child {
            name,
            spec: enc.to_spec(),
        })
    }

    /// Make an outer name the body references available inside the body
    /// program as a cascaded extern typed by the parent's wire. Names
    /// the body defines itself, and names the parent does not define,
    /// are left alone; the latter surface as unknown wires when the
    /// body compiles.
    fn cascade_ref(&mut self, asm: &PolydatAssembler, r: String, ctx: &mut BodyContext) {
        if ctx.elements.iter().any(|(n, _)| *n == r)
            || ctx.cascade.iter().any(|(n, _, _)| *n == r)
            || ctx.producers.contains(&r)
        {
            return;
        }
        if let Some(ty) = scope_wire_type(asm, &r) {
            let idx = self.push_input(r.clone());
            ctx.cascade.push((r, idx, ty.to_keyword().to_string()));
        }
    }

    /// polytile.md §5.4: a projection's comprehension must have bounded
    /// cardinality.
    fn check_bounded(
        &self,
        c: &crate::iteration::comprehension::Comprehension,
        text: &str,
    ) -> Result<(), String> {
        use crate::iteration::comprehension::Comprehension as K;
        use crate::iteration::comprehension::cardinality::CardinalityClass as C;
        use crate::iteration::comprehension::strategy::StrategyName as S;
        // Sampling a continuous source needs a space-filling strategy;
        // say so here rather than when the first render fails.
        if let K::Order {
            child, strategy, ..
        } = c
            && crate::iteration::comprehension::runtime::has_continuous_axis(child)
            && !matches!(
                strategy,
                S::Halton | S::Sobol | S::Lhs | S::Shuffle | S::Extrema
            )
        {
            return Err(format!(
                "tile '{}': projection `for {text}` orders a continuous source with `{strategy:?}`; \
                 a continuous source needs a sampling strategy: halton, sobol, lhs, shuffle, or extrema",
                self.tile_name
            ));
        }
        match c.metadata().cardinality {
            C::Bounded(_) | C::BoundedAtMost(_) => Ok(()),
            // A generator or parameter list with no cardinality hint
            // reports unbounded because its count is unknown, not
            // infinite. Its finiteness is the source's own contract, as
            // it is for the `for` construct, so it projects.
            C::Unbounded if has_unhinted_source(c) => Ok(()),
            C::Unbounded => Err(format!(
                "tile '{}': projection `for {text}` has unbounded cardinality; a projection renders once per tuple and needs a finite source",
                self.tile_name
            )),
            // A continuous interval has no finite tuple set of its own;
            // an order strategy with a count samples one.
            C::Continuous { .. } | C::ContinuousAtMost { .. } | C::Hybrid(_) => Err(format!(
                "tile '{}': projection `for {text}` ranges over a continuous source, which has no finite tuple set; \
                 add `order <strategy>/<count>` (halton, sobol, lhs, or shuffle) to sample that many points",
                self.tile_name
            )),
        }
    }

    /// A filter predicate may name the comprehension's own elements;
    /// a `{name}` for a wire outside it has no value at render time.
    fn check_predicates(
        &self,
        c: &crate::iteration::comprehension::Comprehension,
        text: &str,
    ) -> Result<(), String> {
        let elements = c.coordinate_names();
        for pred in filter_predicates(c) {
            for name in placeholder_names(&pred) {
                if !elements.contains(&name) {
                    return Err(format!(
                        "tile '{}': projection `for {text}`: predicate placeholder `{{{name}}}` names a wire outside the comprehension; \
                         a projection's predicate sees only its elements",
                        self.tile_name
                    ));
                }
            }
        }
        Ok(())
    }

    /// A projection inside a projection body (polytile.md §5.4). The body
    /// program is Polydat source, so the nested projection becomes a
    /// `tile` statement inside it, compiled by this same lowering one
    /// level down; the outer body reads the nested tile's text through a
    /// raw hole. Producers the nested source names are re-bound inside
    /// the body program from their original text.
    fn nested_projection(
        &mut self,
        compiler: &mut Compiler,
        asm: &mut PolydatAssembler,
        source: &ForSource,
        sep: &Option<String>,
        body: &[TilePiece],
        ctx: &mut BodyContext,
    ) -> Result<TileOp, String> {
        // Validate the nested source here, in the enclosing scope, so a
        // bad source is this tile's error and its element names are known.
        let (comprehension, warnings) = super::traversal::resolve_source_with(
            source,
            &compiler.producers_seen,
            compiler.validation_mode(),
            &compiler.source_scope(),
        )
        .map_err(|e| format!("tile '{}': nested projection: {e}", self.tile_name))?;
        compiler
            .pending_events
            .extend(super::traversal::warning_events(source, &warnings));
        self.check_bounded(&comprehension, &source.to_text())?;
        self.check_predicates(&comprehension, &source.to_text())?;
        let mut probe = |expr: &str| self.generator_type(compiler, asm, expr, Some(&*ctx));
        let reference = |name: &str| self.reference_type(asm, name, Some(&*ctx));
        let nested_elements =
            super::traversal::element_types(&comprehension, &mut probe, &reference).map_err(
                |e| {
                    format!(
                        "tile '{}': nested projection `for {}`: {e}",
                        self.tile_name,
                        source.to_text()
                    )
                },
            )?;
        // Generator expressions of the nested source read the scope's
        // wires; they must reach the body program too, and so must the
        // wire of a projection that is a whole source.
        for projection in comprehension.source_projections() {
            self.cascade_ref(asm, projection.wire(), ctx);
        }
        for clause in generator_clauses(&comprehension) {
            if let Ok(expr) = super::tile::parse_hole_expr(&clause.expr) {
                let mut refs = BTreeSet::new();
                collect_expr_refs(&expr, &mut refs);
                for r in refs {
                    self.cascade_ref(asm, r, ctx);
                }
            }
        }
        // Producers the source names, directly or as a derivation base,
        // are re-bound in the body program from their original text.
        let producer = match &source.kind {
            ForSourceKind::Producer(n) | ForSourceKind::Derived { base: n, .. } => Some(n.clone()),
            ForSourceKind::Comprehension(_) => None,
        };
        if let Some(name) = producer
            && !ctx.producers.contains(&name)
        {
            let p = compiler
                .producers_seen
                .iter()
                .rev()
                .find(|p| p.name == name)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "tile '{}': producer '{name}' is not bound before this tile",
                        self.tile_name
                    )
                })?;
            for r in placeholder_names(&p.source_text) {
                self.cascade_ref(asm, r, ctx);
            }
            ctx.producers.push(name.clone());
            ctx.bindings
                .push(format!("{name} := for {}", p.source_text));
        }
        for r in placeholder_names(&source.to_text()) {
            self.cascade_ref(asm, r, ctx);
        }
        // Every outer wire the nested body reads must reach the body
        // program; the nested tile then cascades it one level further.
        let mut refs = BTreeSet::new();
        collect_piece_refs(body, &compiler.producers_seen, &mut refs);
        for r in refs {
            if nested_elements.iter().any(|(n, _)| *n == r) {
                continue;
            }
            self.cascade_ref(asm, r, ctx);
        }
        let piece = TilePiece::Projection {
            source: source.clone(),
            sep: sep.clone(),
            body: body.to_vec(),
            span: self.span,
        };
        let text = render_template(std::slice::from_ref(&piece), &self.options);
        let name = format!("__b{}", ctx.counter);
        ctx.counter += 1;
        let defaults = TileOptions::default();
        let mut opts = Vec::new();
        if self.options.open != defaults.open || self.options.close != defaults.close {
            opts.push(format!(
                "delims \"{}\" \"{}\"",
                escape_polydat_string(&self.options.open),
                escape_polydat_string(&self.options.close)
            ));
        }
        if self.options.sigil != defaults.sigil {
            opts.push(format!(
                "sigil \"{}\"",
                escape_polydat_string(&self.options.sigil)
            ));
        }
        if self.strict {
            opts.push("strict".to_string());
        }
        // Inside a JSON string the nested tile's holes must escape as
        // text from its first byte; the option carries the position.
        if self.in_string {
            opts.push("instring".to_string());
        }
        let opts = if opts.is_empty() {
            String::new()
        } else {
            format!(" ({})", opts.join(", "))
        };
        ctx.bindings.push(format!(
            "tile {name} : {}{opts} := \"{}\"",
            self.encoding,
            escape_polydat_string(&text)
        ));
        // The nested tile's text is complete: it is copied as it is.
        let raw = HoleEncoding {
            encoding: self.encoding.clone(),
            position: HolePosition::Text,
            ty: None,
            format: None,
            raw: true,
            cond: false,
        };
        Ok(TileOp::Hole(HoleSource::Child {
            name,
            spec: raw.to_spec(),
        }))
    }

    fn push_input(&mut self, name: String) -> usize {
        if let Some(i) = self.inputs.iter().position(|n| *n == name) {
            return i;
        }
        self.inputs.push(name);
        self.inputs.len() - 1
    }

    fn next_name(&mut self, kind: &str) -> String {
        let n = self.hole_counter;
        self.hole_counter += 1;
        format!("__tile_{}_{kind}{n}", self.tile_name)
    }

    fn position(&self) -> HolePosition {
        if self.encoding != "json" {
            HolePosition::Text
        } else if self.in_string {
            HolePosition::InString
        } else {
            HolePosition::Value
        }
    }

    /// Track whether static JSON text ends inside a string literal.
    fn track_string_state(&mut self, s: &str) {
        if self.encoding != "json" {
            return;
        }
        let mut escaped = false;
        for c in s.chars() {
            if self.in_string {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    self.in_string = false;
                }
            } else if c == '"' {
                self.in_string = true;
            }
        }
    }
}

/// The type of the wire `name` in the program `asm` assembles: a node's
/// output type, an extern's declared type, and `u64` for a coordinate
/// input. `None` when the program has no such wire.
fn scope_wire_type(asm: &PolydatAssembler, name: &str) -> Option<PortType> {
    asm.node_output_type(name).or_else(|| {
        asm.input_names()
            .contains(&name)
            .then(|| asm.input_type(name).unwrap_or(PortType::U64))
    })
}

/// Counts over a skeleton for `explain tiles`.
#[derive(Default)]
struct SkeletonShape {
    statics: usize,
    static_bytes: usize,
    holes: usize,
    branches: usize,
    projections: usize,
}

impl SkeletonShape {
    fn count(&mut self, ops: &[TileOp]) {
        for op in ops {
            match op {
                TileOp::Static(s) => {
                    self.statics += 1;
                    self.static_bytes += s.len();
                }
                TileOp::Hole(_) => self.holes += 1,
                TileOp::Branch {
                    then, otherwise, ..
                } => {
                    self.branches += 1;
                    self.count(then);
                    self.count(otherwise);
                }
                TileOp::Repeat { body, .. } => {
                    self.projections += 1;
                    self.count(body);
                }
            }
        }
    }
}

/// The wires the projections `expr` reads flatten to
/// (`rows.partitions` reads `rows__partitions`).
fn projection_wires(expr: &Expr) -> Vec<String> {
    let mut projections = Vec::new();
    collect_projection_refs(expr, &mut projections);
    projections.iter().map(ProjectionRef::wire).collect()
}

/// Wire names a run of pieces references: hole expressions, branch
/// conditions, `{name}` placeholders in nested projection sources, the
/// wires their generator expressions read, and the wire of each
/// projection read anywhere among them.
fn collect_piece_refs(
    pieces: &[TilePiece],
    producers: &[super::traversal::Producer],
    out: &mut BTreeSet<String>,
) {
    for p in pieces {
        match p {
            TilePiece::Static(_) => {}
            TilePiece::Hole(h) => {
                collect_expr_refs(&h.expr, out);
                out.extend(projection_wires(&h.expr));
            }
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                collect_expr_refs(cond, out);
                out.extend(projection_wires(cond));
                collect_piece_refs(then, producers, out);
                if let Some(o) = otherwise {
                    collect_piece_refs(o, producers, out);
                }
            }
            TilePiece::Projection { source, body, .. } => {
                out.extend(placeholder_names(&source.to_text()));
                if let ForSourceKind::Producer(n) | ForSourceKind::Derived { base: n, .. } =
                    &source.kind
                {
                    out.insert(n.clone());
                }
                if let Ok(c) = super::traversal::resolve_source(source, producers) {
                    out.extend(c.source_projections().iter().map(ProjectionRef::wire));
                    for clause in generator_clauses(&c) {
                        if let Ok(expr) = super::tile::parse_hole_expr(&clause.expr) {
                            collect_expr_refs(&expr, out);
                        }
                    }
                }
                collect_piece_refs(body, producers, out);
            }
        }
    }
}

/// A clause whose source is an expression over the scope a projection
/// is written in.
struct ScopeClause {
    /// The element the clause binds.
    element: String,
    /// The expression: a generator call, or the name a placeholder
    /// reads.
    expr: String,
    /// Whether the source is a placeholder (`{name}`) rather than a
    /// generator call.
    placeholder: bool,
}

/// The clauses of `c` that read the scope the projection is written
/// in: each generator-call clause, and each clause whose whole source
/// is a placeholder of one plain name, which reads what the bare name
/// reads (comprehension_forms.md §3.1.5). A source that is one name an
/// earlier clause of the same product binds reads that element, bare
/// or as a placeholder, so it is the evaluator's, as it is in a `for`;
/// so is a placeholder of a composed name.
fn generator_clauses(c: &crate::iteration::comprehension::Comprehension) -> Vec<ScopeClause> {
    let mut out = Vec::new();
    collect_scope_clauses(c, &[], &mut out);
    out
}

/// [`generator_clauses`] under `prior`, the names the clauses before
/// `c` in the products around it bind: what the evaluator holds in
/// front of the scope when it reads `c`'s sources.
fn collect_scope_clauses(
    c: &crate::iteration::comprehension::Comprehension,
    prior: &[String],
    out: &mut Vec<ScopeClause>,
) {
    use crate::iteration::comprehension::Comprehension as K;
    use crate::iteration::comprehension::source::Source;
    let element = |read: &str| prior.iter().any(|name| name == read);
    match c {
        K::Clause {
            name,
            source: Source::Generator { expr, .. },
        } => {
            if !element(expr.trim()) {
                out.push(ScopeClause {
                    element: name.clone(),
                    expr: expr.clone(),
                    placeholder: false,
                });
            }
        }
        K::Clause {
            name,
            source: Source::WorkloadParamList { name: read, .. },
        } => {
            let read = read.trim();
            if super::traversal::is_plain_name(read) && !element(read) {
                out.push(ScopeClause {
                    element: name.clone(),
                    expr: read.to_string(),
                    placeholder: true,
                });
            }
        }
        K::Clause { .. } => {}
        // Each child of a product is read with the elements of the
        // children before it bound.
        K::Cartesian { children } => {
            let mut bound = prior.to_vec();
            for ch in children {
                collect_scope_clauses(ch, &bound, out);
                bound.extend(ch.coordinate_names());
            }
        }
        K::Zip { children, .. } | K::Union { children } => {
            for ch in children {
                collect_scope_clauses(ch, prior, out);
            }
        }
        K::Filter { child, .. } | K::Order { child, .. } => {
            collect_scope_clauses(child, prior, out)
        }
    }
}

/// Every filter predicate in a comprehension.
fn filter_predicates(c: &crate::iteration::comprehension::Comprehension) -> Vec<String> {
    use crate::iteration::comprehension::Comprehension as K;
    let mut out = Vec::new();
    match c {
        K::Clause { .. } => {}
        K::Cartesian { children } | K::Zip { children, .. } | K::Union { children } => {
            for ch in children {
                out.extend(filter_predicates(ch));
            }
        }
        K::Filter { child, predicate } => {
            out.push(predicate.clone());
            out.extend(filter_predicates(child));
        }
        K::Order { child, .. } => out.extend(filter_predicates(child)),
    }
    out
}

/// Whether a comprehension draws on a generator call or a workload
/// parameter list that carries no cardinality hint.
fn has_unhinted_source(c: &crate::iteration::comprehension::Comprehension) -> bool {
    use crate::iteration::comprehension::Comprehension as K;
    use crate::iteration::comprehension::source::Source;
    match c {
        K::Clause { source, .. } => matches!(
            source,
            Source::Generator {
                cardinality_hint: None,
                ..
            } | Source::WorkloadParamList { len_hint: None, .. }
        ),
        K::Cartesian { children } | K::Zip { children, .. } | K::Union { children } => {
            children.iter().any(has_unhinted_source)
        }
        K::Filter { child, .. } | K::Order { child, .. } => has_unhinted_source(child),
    }
}

/// `{name}` placeholders in comprehension text.
fn placeholder_names(text: &str) -> Vec<String> {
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

/// Escape text for a Polydat string literal.
fn escape_polydat_string(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
}

fn is_numeric(t: PortType) -> bool {
    matches!(
        t,
        PortType::U64
            | PortType::I64
            | PortType::F64
            | PortType::U32
            | PortType::I32
            | PortType::F32
            | PortType::U16
            | PortType::I16
            | PortType::U8
            | PortType::I8
            | PortType::F16
            | PortType::U128
            | PortType::I128
    )
}

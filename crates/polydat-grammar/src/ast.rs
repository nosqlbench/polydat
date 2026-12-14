// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Abstract syntax tree for the Polydat DSL.

use crate::lexer::Span;

/// A complete `.polydat` file.
#[derive(Debug, Clone)]
pub struct PolydatFile {
    /// The statements, in document order.
    pub statements: Vec<Statement>,
}

/// A top-level statement.
#[derive(Debug, Clone)]
pub enum Statement {
    /// `input name[: type]` — declares one per-cycle kernel input slot.
    /// The name becomes both an input slot (settable via `set_input`)
    /// and a passthrough output (readable via `get_constant`/`pull`).
    ///
    /// Surface forms (parser desugars the tuple into N `InputDecl`s,
    /// mirroring the module-signature param-list shape from
    /// a host-provided cycle module):
    /// ```text
    /// input cycle: u64
    /// input (cycle: u64, thread: u64)
    /// ```
    InputDecl(InputDecl),
    /// A name-to-expression binding. The modifier on the
    /// binding determines its lifecycle:
    ///
    /// - **no modifier** — per-cycle: re-evaluated every cycle.
    /// - **`const`** — effectively-const for the scope's
    ///   lifetime: materialized at the earliest opportunity
    ///   (compile-time fold if the RHS is fold-eligible,
    ///   otherwise scope-init pull after materialize-wiring
    ///   has populated extern slots). Authors don't need to
    ///   know which path the runtime takes — the contract is
    ///   "fixed once, then immutable."
    /// - **`shared`** — cell-backed, mutable across kernel
    ///   instances in the same lineage. See
    ///   `crates/polydat/docs/design/scope_model.md` §6
    ///   "Shared mutable bindings".
    /// - **`volatile`** — re-evaluated on every pull and never
    ///   constant-folded. The program's canonical hash
    ///   (`scope_model.md` §8) covers the binding's expression
    ///   and its `volatile` flag, never a value it produced.
    ///
    /// Surface forms:
    /// ```text
    /// x := mul(cycle, 2)                  // per-cycle
    /// const pi := 3.14                    // const, folds at compile
    /// const ann_opts := str_concat(...)   // const, materializes at scope-init
    /// shared budget := 100                // shared cell
    /// (a, b) := split_pair(...)           // tuple destructuring
    /// ```
    Binding(Binding),
    /// `name(param: type, ...) -> (output: type, ...) := { body }`
    ModuleDef(ModuleDef),
    /// `extern name: type = default`
    ExternPort(ExternPort),
    /// `cursor name = Cursor()` or `cursor name = constructor_expr`
    Cursor(CursorDecl),
    /// `pragma <name>` — a directive opting the scope it is written
    /// in, and every scope nested in it, into a compile-time check
    /// (polydat_grammar.md §14).
    /// First-class grammar, distinct from line
    /// comments. Recognised pragmas trigger
    /// `CompileEvent::PragmaAcknowledged`; unknown names trigger
    /// `CompileEvent::UnknownPragma` and are otherwise ignored
    /// (forward-compatible).
    Pragma {
        /// The pragma's name, after the `pragma` keyword.
        name: String,
        /// Where the pragma appears.
        span: Span,
    },
    /// `for <source> { body }` — a traversal scope (for_traversal.md §3.2).
    /// One child scope activates per tuple of the source; the
    /// comprehension's element names are wires inside the body.
    For(ForStmt),
    /// `tile name : encoding (options) := body` — a compiled variate
    /// template (polytile.md §2).
    Tile(TileDef),
    /// `type Name := {member: type, …}` or `type Name := fn(T, …) -> T`
    /// — a named record type (type_system.md §8) or function type
    /// (type_system.md §9), declared once per scope and usable wherever
    /// a type is written.
    TypeDef(TypeDef),
}

/// A `type` declaration: a name for a record type (type_system.md §8)
/// or a function type (type_system.md §9).
///
/// ```text
/// type Welford := {n: u64, mean: f64, m2: f64}
/// type Step := fn(Welford, f64) -> Welford
/// ```
///
/// Types are structural, so the name is an alias: two record types with
/// the same members, in the same order, of the same types, are one type
/// whatever they are called, and so are two function types with the same
/// parameter and result types.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDef {
    /// The alias.
    pub name: String,
    /// The type it names: a [`TypeExpr::Record`] or a
    /// [`TypeExpr::Function`].
    pub ty: TypeExpr,
    /// Where the declaration appears.
    pub span: Span,
}

/// A type as a declaration writes it (type_system.md §8, §9): a type
/// keyword, the name of a `type` alias, a record type written out, or a
/// function type.
///
/// The parser accepts any name here; the compiler resolves a name that
/// is not a keyword against the scope's `type` declarations, and
/// refuses one that names nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeExpr {
    /// A type keyword (`u64`, `vec_f64`) or a `type` alias (`Welford`).
    Named(String),
    /// `{name: type, …}`: a record type, its members in order.
    Record(Vec<RecordMember>),
    /// `fn(T, …) -> T`: a function type (type_system.md §9), the type of
    /// a module parameter that takes a function at build. Its result is
    /// one type, a record for several values. `fn(...) -> T` is
    /// variadic: a function of any parameters that answers a `T`.
    Function {
        /// The parameters' types, in order; empty for a variadic type.
        params: Vec<TypeExpr>,
        /// Whether the type is `fn(...) -> T`, which takes a function of
        /// any parameters.
        variadic: bool,
        /// The result's type.
        result: Box<TypeExpr>,
    },
}

impl TypeExpr {
    /// The type keyword this names, when it is a keyword and not an
    /// alias or a record.
    pub fn keyword(&self) -> Option<&str> {
        match self {
            TypeExpr::Named(name) if crate::PortType::from_keyword(name).is_some() => Some(name),
            _ => None,
        }
    }

    /// The type as source text: a name as written, a record as
    /// `{name: type, …}`, a function type as `fn(T, …) -> T`.
    pub fn to_text(&self) -> String {
        match self {
            TypeExpr::Named(name) => name.clone(),
            TypeExpr::Record(members) => record_text(members),
            TypeExpr::Function {
                params,
                variadic: true,
                result,
            } if params.is_empty() => format!("fn(...) -> {}", result.to_text()),
            TypeExpr::Function { params, result, .. } => format!(
                "fn({}) -> {}",
                params
                    .iter()
                    .map(TypeExpr::to_text)
                    .collect::<Vec<_>>()
                    .join(", "),
                result.to_text()
            ),
        }
    }
}

impl std::fmt::Display for TypeExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_text())
    }
}

/// One member of a record type: its name and its type.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordMember {
    /// The member's name.
    pub name: String,
    /// The member's type, which may itself be a record.
    pub ty: TypeExpr,
}

/// A record type's members as source text: `{name: type, …}`.
pub fn record_text(members: &[RecordMember]) -> String {
    let parts: Vec<String> = members
        .iter()
        .map(|m| format!("{}: {}", m.name, m.ty.to_text()))
        .collect();
    format!("{{{}}}", parts.join(", "))
}

/// Per-tile template options (polytile.md §2.3): the hole delimiters, the
/// directive sigil, and strictness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileOptions {
    /// The text that opens a hole, `${` by default.
    pub open: String,
    /// The text that closes a hole, `}` by default.
    pub close: String,
    /// The directive sigil, `@` by default.
    pub sigil: String,
    /// Whether an unknown hole or directive is an error rather than text.
    pub strict: bool,
    /// The body begins inside a JSON string literal (`instring`): holes
    /// encode as escaped text from the first byte. The compiler sets
    /// this on the tile it makes for a projection nested in a string
    /// position; authors rarely need it.
    pub in_string: bool,
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            open: "${".into(),
            close: "}".into(),
            sigil: "@".into(),
            strict: false,
            in_string: false,
        }
    }
}

/// How a tile body was written, so the printer can reproduce it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileBodyKind {
    /// A brace- or bracket-balanced block, as `json` templates are written.
    Block,
    /// Text between `<<<` and `>>>`.
    Heredoc,
    /// An ordinary string literal.
    Literal,
}

/// A tile definition: its header, its raw body, and the parsed template.
#[derive(Debug, Clone)]
pub struct TileDef {
    /// The tile's name: the wire it binds.
    pub name: String,
    /// The declared encoding, such as `json` or `csv`, if any.
    pub encoding: Option<String>,
    /// The delimiter and strictness options.
    pub options: TileOptions,
    /// How the body was written: heredoc, block, or string literal.
    /// Presentation, not content: it decides how the body is delimited
    /// when the tile is printed.
    pub body_kind: TileBodyKind,
    /// The template: static runs, holes, projections, and branches.
    /// This is the tile's body — the only representation of it. Text
    /// admitted from source is parsed into pieces under the options in
    /// force at that moment and is not kept beside them.
    pub pieces: Vec<TilePiece>,
    /// Where the definition appears.
    pub span: Span,
}

impl TileDef {
    /// A tile whose body is admitted as **text**, parsed into pieces
    /// under the tile's own options.
    ///
    /// The text is consumed by this call: what the tile holds
    /// afterwards is the template it parsed to. Reading the body back
    /// renders from those pieces ([`Self::body_text`]), so the body a
    /// tile prints is always the body it renders (polytile.md §3).
    pub fn from_body(
        name: impl Into<String>,
        encoding: Option<String>,
        options: TileOptions,
        body_kind: TileBodyKind,
        body: impl Into<String>,
        span: Span,
    ) -> Result<Self, String> {
        let pieces =
            crate::tile::parse_template(&body.into(), encoding.as_deref(), &options, span)?;
        Ok(Self::from_pieces(
            name, encoding, options, body_kind, pieces, span,
        ))
    }

    /// A tile whose body is admitted as **pieces**, built directly.
    ///
    /// The counterpart of [`Self::from_body`], and the same tile: a
    /// template composed programmatically and one parsed from text that
    /// renders the same pieces are equal as tiles, because the pieces
    /// are what a tile is. Pieces from either source compose by
    /// concatenation, so a template may be assembled from parsed
    /// fragments, hand-built pieces, or any mixture, in any order.
    pub fn from_pieces(
        name: impl Into<String>,
        encoding: Option<String>,
        options: TileOptions,
        body_kind: TileBodyKind,
        pieces: Vec<TilePiece>,
        span: Span,
    ) -> Self {
        TileDef {
            name: name.into(),
            encoding,
            options,
            body_kind,
            pieces,
            span,
        }
    }

    /// The body as template text, rendered from the pieces under this
    /// tile's own delimiters and sigil.
    ///
    /// Canonical rather than verbatim: a tile parsed from source does
    /// not keep the author's spacing, the same way the projector does
    /// not keep the spacing around a binary operator. Re-parsing this
    /// text under the same options yields the same pieces.
    pub fn body_text(&self) -> String {
        crate::tile::render_template(&self.pieces, self.encoding.as_deref(), &self.options)
    }
}

/// One element of a parsed template.
#[derive(Debug, Clone)]
pub enum TilePiece {
    /// Bytes copied as written.
    Static(String),
    /// `${expr : type | format !}`.
    Hole(TileHole),
    /// `@for <source> [sep "..."] { body }`.
    Projection {
        /// What the projection iterates.
        source: ForSource,
        /// The separator emitted between tuples, if any.
        sep: Option<String>,
        /// The template rendered once per tuple.
        body: Vec<TilePiece>,
        /// Where the directive appears.
        span: Span,
    },
    /// `@if cond { body } [@else { body }]`.
    Branch {
        /// The condition, a boolean expression.
        cond: Expr,
        /// The template rendered when the condition holds.
        then: Vec<TilePiece>,
        /// The template rendered otherwise, if an `@else` was written.
        otherwise: Option<Vec<TilePiece>>,
        /// Where the directive appears.
        span: Span,
    },
}

/// A hole: an expression with an optional declared type, format spec,
/// and raw flag.
#[derive(Debug, Clone)]
pub struct TileHole {
    /// The expression the hole evaluates.
    pub expr: Expr,
    /// The declared type after the colon, if any.
    pub decl_type: Option<String>,
    /// The format after the bar, if any.
    pub format: Option<String>,
    /// Whether the value is emitted without the encoding's escaping.
    pub raw: bool,
    /// Where the hole appears.
    pub span: Span,
}

impl TileHole {
    /// The hole's body as template text, between the delimiters: the
    /// expression, then the declared type, the format, and the raw
    /// marker where each is present.
    ///
    /// This is the hole's only textual form. A hole parsed from source
    /// does not keep what was written, because the parts are what the
    /// renderer and the compiler read, and a second copy of the same
    /// thing is a second thing to disagree. Spacing the author used
    /// inside the delimiters is not reproduced, exactly as the
    /// projector does not reproduce the spacing around a binary
    /// operator.
    pub fn to_text(&self) -> String {
        let mut out = crate::pprint::pp_expr(&self.expr);
        if let Some(ty) = &self.decl_type {
            out.push_str(": ");
            out.push_str(ty);
        }
        if let Some(fmt) = &self.format {
            out.push_str(" | ");
            out.push_str(fmt);
        }
        if self.raw {
            out.push('!');
        }
        out
    }
}

/// What a `for` iterates: inline comprehension text, or the name of a
/// bound producer wire.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ForSource {
    /// What the source denotes. This is the source: its text is
    /// rendered from here ([`ForSource::to_text`]), never stored
    /// beside it, so a source cannot read as one thing and traverse
    /// another.
    pub kind: ForSourceKind,
    /// Where the source appears, for diagnostics. Position is
    /// provenance and belongs on the node; a copy of the text the
    /// author wrote is not provenance, it is a second answer to a
    /// question that has one.
    pub span: Span,
}

#[derive(Debug, Clone)]
/// The parsed form of a `for` source.
pub enum ForSourceKind {
    /// A bare identifier naming a `Streamer` wire bound by a `for`
    /// expression elsewhere in scope.
    Producer(String),
    /// Comprehension text, parsed to the algebra AST.
    Comprehension(crate::comprehension::Comprehension),
    /// A derivation of a bound producer: `base where <pred>`,
    /// `base order <spec>`, or both (for_traversal.md §3.1). Resolved against
    /// the producer at compile time.
    Derived {
        /// The producer wire the derivation starts from.
        base: String,
        /// The `where` predicate text, if any.
        filter: Option<String>,
        /// The `order` specification text, if any.
        order: Option<String>,
    },
}

impl ForSource {
    /// A traversal source over a comprehension, its text the tree's
    /// canonical text
    /// ([`Comprehension::to_text`](crate::comprehension::Comprehension::to_text)).
    /// `None` when the
    /// tree is outside the text grammar, so a source never carries a
    /// text that reads back as a different comprehension.
    pub fn comprehension(tree: crate::comprehension::Comprehension, span: Span) -> Option<Self> {
        // The guarantee `to_text` rests on, and it is the round trip,
        // not merely the existence of a text: this tree must write as
        // text that reads back as this tree. A tree that writes
        // something meaning anything else — or nothing the parser
        // accepts — has no source, so the shape can never reach a
        // program and be projected as one comprehension while
        // traversing another.
        let text = tree.to_text()?;
        if crate::comprehension::spec::parse_comprehension_algebra(&text).ok()? != tree {
            return None;
        }
        Some(ForSource {
            kind: ForSourceKind::Comprehension(tree),
            span,
        })
    }

    /// A traversal source naming a producer bound in the same scope.
    pub fn producer(name: impl Into<String>, span: Span) -> Self {
        ForSource {
            kind: ForSourceKind::Producer(name.into()),
            span,
        }
    }

    /// A traversal source deriving from a bound producer: the base
    /// with an optional filter and order, written as the text writes
    /// them.
    pub fn derived(
        base: impl Into<String>,
        filter: Option<String>,
        order: Option<String>,
        span: Span,
    ) -> Self {
        ForSource {
            kind: ForSourceKind::Derived {
                base: base.into(),
                filter,
                order,
            },
            span,
        }
    }

    /// The source as the text after `for` writes it, rendered from
    /// what it denotes.
    ///
    /// A comprehension renders through
    /// [`Comprehension::to_text`](crate::comprehension::Comprehension::to_text),
    /// a producer is its name, and a derivation is its base with the
    /// `where` and `order` it carries. Re-reading the result yields
    /// the same source, so nothing downstream can traverse one thing
    /// and report another.
    ///
    /// Total for every source that exists: [`Self::comprehension`]
    /// refuses a tree the text cannot write, so the fallback below is
    /// unreachable through the constructors. It renders a form no
    /// parser accepts rather than a plausible one, so a source that
    /// somehow evaded them fails loudly at the next read instead of
    /// quietly meaning something else.
    pub fn to_text(&self) -> String {
        match &self.kind {
            ForSourceKind::Producer(name) => name.clone(),
            ForSourceKind::Comprehension(tree) => tree
                .to_text()
                .unwrap_or_else(|| "«comprehension with no text form»".to_string()),
            ForSourceKind::Derived {
                base,
                filter,
                order,
            } => {
                let mut text = base.clone();
                if let Some(predicate) = filter {
                    text.push_str(&format!(" where {predicate}"));
                }
                if let Some(spec) = order {
                    text.push_str(&format!(" order {spec}"));
                }
                text
            }
        }
    }

    /// The element names the source dispenses, when known statically.
    /// A producer reference or derivation resolves its names at compile
    /// time.
    pub fn element_names(&self) -> Vec<String> {
        match &self.kind {
            ForSourceKind::Producer(_) | ForSourceKind::Derived { .. } => Vec::new(),
            ForSourceKind::Comprehension(c) => c.coordinate_names(),
        }
    }
}

/// A traversal statement: `for <source> { statements }`.
#[derive(Debug, Clone)]
pub struct ForStmt {
    /// What the traversal iterates.
    pub source: ForSource,
    /// The body: one child scope per tuple.
    pub body: Vec<Statement>,
    /// Where the statement appears.
    pub span: Span,
}

/// An external input port declaration.
///
/// Ports persist across `put_coordinates()` calls within a stanza.
/// Written by capture extraction, read by Polydat nodes.
///
/// ```text
/// extern balance: f64 = 0.0
/// extern session_id: u64 = 0
/// ```
#[derive(Debug, Clone)]
pub struct ExternPort {
    /// The port's name.
    pub name: String,
    /// The declared type keyword.
    pub typ: String,
    /// The default value, if one was written; without one the port is `None` until set.
    pub default: Option<Expr>,
    /// Where the declaration appears.
    pub span: Span,
}

/// One per-cycle kernel input slot.
///
/// Declared by `input <name>[: <type>]` (single) or
/// `input (<name>[: <type>], ...)` (tuple, sugar for N decls).
/// The name participates in the kernel's input-port wiring just
/// like `extern` participates in its port set, but inputs are
/// driven by the runtime cycle pump (cursors, captures, etc.)
/// rather than by external port writes.
///
/// `ty` is `None` when the author omitted the annotation. The input
/// is a `u64` either way: the parser takes any type keyword, and the
/// compiler refuses a program that declares a coordinate anything but
/// `u64` (or a register word, for an explicit register graph).
#[derive(Debug, Clone)]
pub struct InputDecl {
    /// The input's name.
    pub name: String,
    /// The declared type keyword, if one was written.
    pub ty: Option<String>,
    /// Where the declaration appears.
    pub span: Span,
}

/// One wire-coloring keyword. The single enum that names every
/// modifier the grammar recognises before a binding name.
/// Future modifiers are new variants here.
///
/// Each variant maps to a token the lexer emits and a parser
/// branch in `parse_modified_binding`. A binding can carry zero
/// or more of these, stored as a [`BindingModifier`] set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WireModifier {
    /// `const` — effectively-const for the scope's lifetime.
    /// Materialized at the earliest opportunity: compile-time
    /// const-fold when the RHS is fold-eligible, otherwise the
    /// scope-init pull pass after materialize-wiring has
    /// populated extern slots. The runtime contract is "fixed
    /// once per scope activation, then immutable for the rest of
    /// the scope's lifetime." Replaces the former `final` /
    /// `init` distinction — the two were redundant axes of the
    /// same lifecycle, and the surface now collapses to one
    /// keyword whose materialization timing is an internal
    /// optimization.
    Const,
    /// `shared` — mutable cell visible across kernel instances.
    /// The runtime propagates iteration N's end state into
    /// iteration N+1's start state.
    Shared,
    /// `volatile` — the binding is re-evaluated on every pull and
    /// never constant-folded, even where its inputs would allow a
    /// fold. The program's canonical hash (`scope_model.md` §8)
    /// covers the binding's expression and the `volatile` flag; no
    /// value the binding produces is hashed.
    Volatile,
}

/// Set of wire modifiers carried by one binding declaration.
/// Stored as a bitset under the hood; consumers use
/// [`Self::has`] to test for individual modifiers and
/// [`Self::insert`] / `Self::from_iter` to build instances.
///
/// **Validity:** the combinations `const` + `volatile` and
/// `const` + `shared` are rejected at parse time as contradictory
/// (`Self::try_from_iter` is the validating builder). All other
/// combinations are representable.
///
/// Lives on every [`Statement::Binding`] — the modifier set
/// determines the binding's lifecycle. Other statement kinds
/// (`ExternPort`, `InputDecl`, etc.) don't carry modifiers
/// because their semantics are fixed by their statement form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BindingModifier {
    bits: u8,
}

impl BindingModifier {
    /// All-modifiers-off; the default state of an unannotated
    /// binding (per-cycle).
    pub const NONE: Self = Self { bits: 0 };

    /// Single-modifier convenience constants. Tests reach for
    /// these to express their intent compactly.
    pub const CONST: Self = Self {
        bits: Self::bit(WireModifier::Const),
    };
    /// The `shared` modifier alone.
    pub const SHARED: Self = Self {
        bits: Self::bit(WireModifier::Shared),
    };
    /// The `volatile` modifier alone.
    pub const VOLATILE: Self = Self {
        bits: Self::bit(WireModifier::Volatile),
    };

    /// `true` iff `m` is set.
    pub const fn has(&self, m: WireModifier) -> bool {
        self.bits & Self::bit(m) != 0
    }

    /// `true` iff at least one modifier is set.
    pub const fn has_any(&self) -> bool {
        self.bits != 0
    }

    /// Add `m` to the set.
    pub fn insert(&mut self, m: WireModifier) {
        self.bits |= Self::bit(m);
    }

    /// Build a modifier set from an iterator of variants. The
    /// parser uses this after collecting tokens. Rejects the
    /// contradictory `const` + `volatile` combo with a clear
    /// error.
    pub fn try_from_iter<I: IntoIterator<Item = WireModifier>>(
        items: I,
    ) -> Result<Self, &'static str> {
        let mut out = Self::NONE;
        for m in items {
            out.insert(m);
        }
        if out.has(WireModifier::Const) && out.has(WireModifier::Volatile) {
            return Err(
                "modifier conflict: `const` and `volatile` are contradictory \
                 — `const` materializes the value once and freezes it; \
                 `volatile` excludes the wire from const-fold and signals \
                 per-cycle variability. Drop one.",
            );
        }
        if out.has(WireModifier::Const) && out.has(WireModifier::Shared) {
            return Err("modifier conflict: `const` and `shared` are contradictory \
                 — `const` fixes the value for the kernel's life; `shared` \
                 makes the binding a register other scopes write. Drop one: \
                 `shared` alone takes a computed starting value.");
        }
        Ok(out)
    }

    /// Iterate the modifiers in the set, in fixed declaration
    /// order (`Const`, `Shared`, `Volatile`). Used for
    /// re-emission and stable hash output.
    pub fn iter(&self) -> impl Iterator<Item = WireModifier> + '_ {
        const ORDER: &[WireModifier] = &[
            WireModifier::Const,
            WireModifier::Shared,
            WireModifier::Volatile,
        ];
        ORDER.iter().copied().filter(move |m| self.has(*m))
    }

    /// Direct field-style accessors retained for sites that
    /// pattern-match on individual flags. Mechanically derive
    /// from `has(...)` so adding a new modifier is one variant
    /// + one bit assignment + (optionally) one accessor.
    #[inline]
    pub const fn is_const(&self) -> bool {
        self.has(WireModifier::Const)
    }
    #[inline]
    /// `true` iff `shared` is set.
    pub const fn is_shared(&self) -> bool {
        self.has(WireModifier::Shared)
    }
    #[inline]
    /// `true` iff `volatile` is set.
    pub const fn is_volatile(&self) -> bool {
        self.has(WireModifier::Volatile)
    }

    /// Compile-time bit index for a modifier.
    const fn bit(m: WireModifier) -> u8 {
        match m {
            WireModifier::Const => 1 << 0,
            WireModifier::Shared => 1 << 1,
            WireModifier::Volatile => 1 << 2,
        }
    }
}

/// A name-to-expression binding (per-cycle by default;
/// `const`/`shared`/`volatile` modifier changes the
/// lifecycle). Replaces the former `CycleBinding` and
/// `InitBinding` AST variants — the surface unified to one
/// shape `name := expr` (or `(a, b, c) := expr` for tuple
/// destructuring), with the modifier driving runtime
/// lifecycle.
#[derive(Debug, Clone)]
pub struct Binding {
    /// The bound names: one, or several for tuple destructuring.
    pub targets: Vec<String>,
    /// The right-hand side.
    pub value: Expr,
    /// The wire-coloring keywords written before the names.
    pub modifier: BindingModifier,
    /// Optional explicit type annotation — `shared name: f64 := 1`.
    /// Only meaningful on `shared` bindings (scope_model.md §"Type
    /// stability"): it pins the CELL's PortType for life, winning over
    /// literal inference (so `1` vs `1.0` stops being load-bearing).
    /// A record type makes the binding one cell per member
    /// (type_system.md §8). The parser rejects annotations on
    /// non-shared bindings.
    pub type_annotation: Option<TypeExpr>,
    /// Where the binding appears.
    pub span: Span,
    /// Who wrote the binding: the program, or a tool that added it to
    /// the program it runs. A kernel lists the outputs of a program's
    /// binding, and never those of a tool's.
    pub author: BindingAuthor,
}

/// Who wrote a [`Binding`]: what decides whether a kernel lists its
/// outputs (`Kernel::output_names`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BindingAuthor {
    /// The program: its source, a host's assembled binding, or a
    /// binding the compiler rewrites from one of these. Listed.
    #[default]
    Program,
    /// A tool that runs the program and adds the binding to it for its
    /// own use, as the `polydat` CLI adds `__emit` to emit its rows.
    /// Its outputs are read by name, and are not listed.
    Tool,
}

/// A cursor declaration: `cursor name = Cursor() [over partition_source]`
///
/// Declares a named positional cursor. The cursor's extent is
/// discovered at init time by interrogating its downstream consumers
/// for cardinality. The runtime advances the cursor to drive
/// phase iteration.
///
/// The optional `over` clause (cursor_partitions.md §7.2) names a partition source
/// — an in-scope wire that resolves to a `Partition` or a
/// `PartitionList`. When bound, the cursor's effective extent
/// narrows to the named partition's `[start_ord, end_ord)`
/// range; without it, the cursor uses its full declared extent.
#[derive(Debug, Clone)]
pub struct CursorDecl {
    /// The cursor's name.
    pub name: String,
    /// The constructor call, such as `range(0, 100)`.
    pub constructor: Expr,
    /// The `over <expr>` clause (cursor_partitions.md §7.2). The expression is parsed
    /// the same way as any other Polydat expression so authors can
    /// name a sibling cursor's `.partitions` projection
    /// (`q1.partitions`), an element bound by an enclosing `for`,
    /// or a sibling cursor's `.cursor` projection (`q1.cursor`).
    /// `None` means no narrowing —
    /// the cursor uses its full declared extent.
    pub over: Option<Expr>,
    /// Where the declaration appears.
    pub span: Span,
}

/// An expression (right-hand side of a binding).
#[derive(Debug, Clone)]
pub enum Expr {
    /// A bare identifier referencing a wire or init binding: `cycle`, `lut`
    Ident(String, Span),
    /// An integer literal: `1000`
    IntLit(u64, Span),
    /// A float literal: `72.0`
    FloatLit(f64, Span),
    /// A string literal (may contain `{name}` interpolation): `"hello {name}"`
    StringLit(String, Span),
    /// A boolean literal, `true` or `false`: a `bool` wherever it is
    /// written (polydat_grammar.md §2.6, T-BoolLit).
    BoolLit(bool, Span),
    /// A list literal: `[60.0, 20.0, 15.0]`, a constant typed list
    /// (polydat_grammar.md §2.5, T-ArrayLit).
    ArrayLit(Vec<Expr>, Span),
    /// A function call: `hash(cycle)`, `dist_normal(mean: 72.0, stddev: 5.0)`
    Call(CallExpr),
    /// A binary arithmetic operation: `a + b`, `x * 0.25`.
    /// Desugared by the compiler into the equivalent function call.
    BinOp(Box<Expr>, BinOpKind, Box<Expr>),
    /// Unary negation: `-x`.
    /// Desugared by the operand's family (polydat_grammar.md §6.3):
    /// `i64_neg(x)` over an integer, `f64_neg(x)` over a float.
    UnaryNeg(Box<Expr>, Span),
    /// Unary bitwise NOT: `!x`.
    /// Desugared to `u64_not(x)`.
    UnaryBitNot(Box<Expr>, Span),
    /// A dotted name: `base.ordinal`, `rows.partitions`, `p.cv`,
    /// `p.a.b`. It reads the wire its levels flatten to (`p__a__b`): a
    /// cursor's projection, or a member of a record binding
    /// (type_system.md §8).
    FieldAccess {
        /// The wire the field is read from.
        source: String,
        /// The field's name.
        field: String,
        /// Where the projection appears.
        span: Span,
    },
    /// `<expr> as <type>` — a type-coercion cast (polydat_grammar.md
    /// §10). An *optional, alignment-only* type-fusion infill: a no-op
    /// when the inner expression's type already matches the target,
    /// otherwise the compiler inserts the catalog adapter
    /// (type_system.md §3), or errors if the catalog has none. The
    /// cast's type is its target.
    Cast(Box<Expr>, crate::PortType, Span),
    /// `for <comprehension>` in expression position — a comprehension
    /// producer (for_traversal.md §3.1). Binds a `Streamer` wire.
    For(Box<ForSource>),
    /// `<expr>.member` over an expression that is not a name: a member
    /// of a call's record (`stability(xs).level`), of a parenthesized
    /// record expression, or of a member that is itself a record
    /// (`f(x).a.b`) (type_system.md §8). A member of a name is a
    /// [`Expr::FieldAccess`], which reads the member's wire.
    Member {
        /// The record expression the member is read from.
        base: Box<Expr>,
        /// The member's name.
        member: String,
        /// Where the access appears.
        span: Span,
    },
    /// `_`, or `_ as name`: a hole (polydat_grammar.md §8.2), the
    /// argument of a parameter a partial application leaves open. It is
    /// written only as a call's argument, and is never a value: a call
    /// with a hole is a function, which only a function-typed module
    /// parameter takes. `as` after `_` is always an alias, the name the
    /// open parameter is called by wherever the function is applied.
    Hole {
        /// The name the open parameter takes, `extrema` in
        /// `b: _ as extrema`; `None` keeps the parameter's own name.
        alias: Option<String>,
        /// Where the hole appears.
        span: Span,
    },
}

impl Expr {
    /// `base.member`, in the one form each base has (type_system.md
    /// §8): a member of a name, or of a dotted name, is the
    /// [`Expr::FieldAccess`] of the flattened wire (`(p).a` is `p.a`,
    /// and `p.a.b` reads `p__a__b`); a member of any other expression
    /// is an [`Expr::Member`] at `span`.
    pub fn member(base: Expr, member: impl Into<String>, span: Span) -> Expr {
        let member = member.into();
        match base {
            Expr::Ident(source, at) => Expr::FieldAccess {
                source,
                field: member,
                span: at,
            },
            Expr::FieldAccess {
                source,
                field,
                span: at,
            } => Expr::FieldAccess {
                source: format!("{source}__{field}"),
                field: member,
                span: at,
            },
            other => Expr::Member {
                base: Box::new(other),
                member,
                span,
            },
        }
    }
}

/// Binary operator kind.
///
/// An arithmetic, bitwise or comparison operator desugars to the node of
/// its operands' family (polydat_grammar.md §6.2): the `u64_*` node over
/// unsigned integers and `bool`s, the `i64_*` node over integers `i64`
/// holds with one of them signed, the `f64_*` node beside a float.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOpKind {
    /// `+` — `u64_add`, `i64_add` or `f64_add`, by the operands'
    /// family; `str_concat` beside a `str`
    Add,
    /// `-` — `u64_sub`, `i64_sub` or `f64_sub`, by the operands' family
    Sub,
    /// `*` — `u64_mul`, `i64_mul` or `f64_mul`, by the operands' family
    Mul,
    /// `/` — `u64_div`, `i64_div` or `f64_div`, by the operands' family
    Div,
    /// `%` — `u64_mod`, `i64_mod` or `f64_mod`, by the operands' family
    Mod,
    /// `**` — desugars to `pow(a, b)` (always f64)
    Pow,
    /// `&` — `u64_and` or `i64_and`, by the operands' family;
    /// `bool_and` between two `bool`s
    BitAnd,
    /// `|` — `u64_or` or `i64_or`, by the operands' family; `bool_or`
    /// between two `bool`s
    BitOr,
    /// `^` — `u64_xor` or `i64_xor`, by the operands' family;
    /// `bool_xor` between two `bool`s
    BitXor,
    /// `<<` — `u64_shl` or `i64_shl`, by the family of the value shifted
    Shl,
    /// `>>` — `u64_shr` (logical) or `i64_shr` (arithmetic), by the
    /// family of the value shifted
    Shr,
    /// `==` — `u64_eq`, `i64_eq`, `f64_eq` or `str_eq`; `bool_eq`
    /// between two `bool`s. Output type is `bool`.
    Eq,
    /// `!=` — `u64_ne`, `i64_ne`, `f64_ne` or `str_ne`; `bool_xor`
    /// between two `bool`s. Output type is `bool`.
    Ne,
    /// `<` — `u64_lt`, `i64_lt` or `f64_lt`. Output type is `bool`.
    Lt,
    /// `>` — `u64_gt`, `i64_gt` or `f64_gt`. Output type is `bool`.
    Gt,
    /// `<=` — `u64_le`, `i64_le` or `f64_le`. Output type is `bool`.
    Le,
    /// `>=` — `u64_ge`, `i64_ge` or `f64_ge`. Output type is `bool`.
    Ge,
    /// `&&` — eager logical-and (polydat_grammar.md §7): both operands
    /// evaluate, each is read for its truth, a `bool`, by the one truth
    /// rule (§7.2), and the two are combined by `bool_and`. Output type
    /// is `bool`. Lowest precedence, below comparison.
    And,
    /// `||` — eager logical-or (polydat_grammar.md §7): `bool_or` of the
    /// two operands' truths, read as for `&&`. Output type is `bool`.
    /// Binds looser than `&&`.
    Or,
}

/// A typed parameter or output in a module signature.
#[derive(Debug, Clone)]
pub struct TypedParam {
    /// The parameter's name.
    pub name: String,
    /// The declared type: a keyword (`u64`), a `type` alias, a record
    /// type (type_system.md §8), or, for a module parameter, a function
    /// type (type_system.md §9).
    pub typ: TypeExpr,
}

/// A formal module definition with typed interface.
///
/// ```text
/// hash_range(input: u64, max: u64) -> (value: u64) := {
///     h := hash(input)
///     value := mod(h, max)
/// }
/// ```
#[derive(Debug, Clone)]
pub struct ModuleDef {
    /// The module's name.
    pub name: String,
    /// The typed inputs, in signature order.
    pub params: Vec<TypedParam>,
    /// The typed outputs, in signature order.
    pub outputs: Vec<TypedParam>,
    /// The module body.
    pub body: Vec<Statement>,
    /// Where the definition appears.
    pub span: Span,
}

/// A function call expression.
#[derive(Debug, Clone)]
pub struct CallExpr {
    /// The function's name.
    pub func: String,
    /// The arguments, in call order.
    pub args: Vec<Arg>,
    /// Where the call appears.
    pub span: Span,
}

/// A function argument: positional or named.
#[derive(Debug, Clone)]
pub enum Arg {
    /// Positional: just an expression
    Positional(Expr),
    /// Named: `name: expr`
    Named(String, Expr),
}

#[cfg(test)]
mod modifier_tests {
    use super::*;

    #[test]
    fn empty_set_has_no_modifiers() {
        let m = BindingModifier::NONE;
        assert!(!m.has_any());
        assert!(!m.is_const() && !m.is_shared() && !m.is_volatile());
    }

    #[test]
    fn single_modifier_consts_match_expected_flags() {
        assert!(BindingModifier::CONST.is_const());
        assert!(!BindingModifier::CONST.is_shared());
        assert!(!BindingModifier::CONST.is_volatile());

        assert!(BindingModifier::SHARED.is_shared());
        assert!(!BindingModifier::SHARED.is_const());

        assert!(BindingModifier::VOLATILE.is_volatile());
        assert!(!BindingModifier::VOLATILE.is_const());
    }

    #[test]
    fn from_iter_collects_combinations() {
        let m = BindingModifier::try_from_iter([WireModifier::Shared, WireModifier::Volatile])
            .expect("shared+volatile is valid");
        assert!(m.is_shared() && m.is_volatile());
        assert!(!m.is_const());
    }

    #[test]
    fn from_iter_rejects_const_plus_shared() {
        let err = BindingModifier::try_from_iter([WireModifier::Shared, WireModifier::Const])
            .expect_err("const+shared must be rejected");
        assert!(
            err.contains("const") && err.contains("shared") && err.contains("register"),
            "error should name both keywords and why: {err}"
        );
    }

    #[test]
    fn from_iter_rejects_const_plus_volatile() {
        let err = BindingModifier::try_from_iter([WireModifier::Const, WireModifier::Volatile])
            .expect_err("const+volatile must be rejected");
        assert!(
            err.contains("const") && err.contains("volatile"),
            "error should name both keywords: {err}"
        );
    }

    #[test]
    fn from_iter_rejects_const_shared_volatile() {
        // Triple combination subsumes the contradiction.
        let err = BindingModifier::try_from_iter([
            WireModifier::Const,
            WireModifier::Shared,
            WireModifier::Volatile,
        ])
        .expect_err("triple combo includes the contradictory pair");
        assert!(err.contains("const") && err.contains("volatile"));
    }

    #[test]
    fn iter_yields_modifiers_in_stable_order() {
        let m =
            BindingModifier::try_from_iter([WireModifier::Volatile, WireModifier::Shared]).unwrap();
        // Insertion order was Volatile, Shared — but iter yields
        // in fixed declaration order: Const, Shared, Volatile.
        let collected: Vec<_> = m.iter().collect();
        assert_eq!(
            collected,
            vec![WireModifier::Shared, WireModifier::Volatile]
        );
    }

    #[test]
    fn equality_distinguishes_combinations() {
        let shared_only = BindingModifier::SHARED;
        let shared_volatile =
            BindingModifier::try_from_iter([WireModifier::Shared, WireModifier::Volatile]).unwrap();
        assert_ne!(
            shared_only, shared_volatile,
            "shared-only must not equal shared+volatile"
        );
    }
}

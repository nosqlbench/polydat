// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `polydat-derive` — proc-macro implementation of
//! [`#[polydat_node]`](polydat_node).
//!
//! The attribute turns a typed free function into a polydat node.
//! From one `fn` it emits the node struct (named after the function
//! in PascalCase), its `new()` constructor, the `PolydatNode` impl
//! (`meta`, `eval`, and the compiled forms the signature allows),
//! and a link-time `NodeRegistration` carrying the `FuncSig` the
//! DSL registry serves. The function's `///` comment becomes the
//! struct's documentation and the signature's `description` (first
//! paragraph) and `help` (the rest).
//!
//! ## Arguments
//!
//! Each argument is classified by its type and attributes:
//!
//! - **Wire** — a per-cycle input. Scalars (`u64`, `i64`, `f64`,
//!   `bool`, the narrower ints, `f32`, `f16`, `u128`, `i128`),
//!   strings (`&str`, `String`, `Arc<str>`), bytes (`&[u8]`,
//!   `Vec<u8>`, `Arc<[u8]>`), JSON (`&serde_json::Value`,
//!   `Arc<serde_json::Value>`), typed vectors (`&[f32]`, `Vec<i64>`,
//!   `&[u64]`, `&[bool]`, ...), SIMD registers (`Bits128`, `[i32; 4]`, ...), `Arc<T>`
//!   handles, and host `Ext` types. `Option<T>` marks an input that
//!   may be unset; `Config<T>` marks a configuration-cost wire.
//!   `#[constraint(Variant)]` attaches a `ConstConstraint` to a
//!   wire input. `#[poly_default(<literal>)]` (a number, a string,
//!   `true`/`false`, or a list of them, `[]`) is the value a call that
//!   leaves the wire out takes in its place (`ParamSpec::wire_default`).
//! - **PolyWire** — a `Value` argument: any runtime type; the output
//!   type of a `Value` return tracks the first PolyWire input. A
//!   `Value` argument or `&[Value]` element that a `Value` return does
//!   not hand on is an untyped reader (`Port::untyped_reader`), so an
//!   `f32` or `f16` reaches it widened to `f64`.
//! - **DeclaredValue** — a `DeclaredValue` argument
//!   (`polydat::derive_support::DeclaredValue`): a PolyWire the body
//!   receives with the port type the node was built with for it, kept
//!   in a node field `<name>_type` and handed over by `eval` and the
//!   slot kit alike. Its port is never an untyped reader, so the body
//!   reads the wire as its type carries it (an `f32` as its bit
//!   pattern) and decodes it by that type. Otherwise it is a `Value`
//!   argument: the first PolyWire is what a `Value` return hands on,
//!   and `same_type(...)` may name it.
//! - **Variadic** — a `&[T]` argument for `T` in `&str`, `String`,
//!   `Value`, or `Variadic<'_, T>` for `T` in `u64`, `bool`, `i64` and
//!   `f64` (whose `&[T]` is a list wire); two consecutive slices form a
//!   split-halves shape. `variadic_min` and `identity` describe the
//!   arity; the generated build refuses a call with fewer wires than
//!   `variadic_min` (pairs, under the split-halves shape). A run of
//!   whole words (`u64`, `i64`, `f64`) reaches a compiled body as the
//!   slot words read in place, with no list built per call.
//! - **Const** — `Const<u64 | f64 | bool | &str>`, a workload
//!   constant captured at construction; `#[poly_default(EXPR)]`
//!   supplies its default. `Const<Vec<C>>` (last) captures every
//!   trailing constant of the call. A constant is a state constant: a
//!   value known when the program is built is in the node as built, and
//!   one fixed only when the kernel is initialized (a `const` over an
//!   `extern`, a `for` element) builds the node per kernel then, in one
//!   program for every value (polydat_grammar.md §8). `#[poly_build("why")]`
//!   marks one the program's code is made from instead, which takes only
//!   a value known when the program is built and refuses a later one
//!   saying why: use it only where a state path is impossible or
//!   unreasonable (`tile_render`'s skeleton, whose bodies are programs).
//! - **Setup** — a `&T` argument with
//!   `#[poly_const(setup_fn, from = source)]`: derived state
//!   computed once in `new()` from the named const arguments
//!   (`from = ()` for none, `from = (a, b)` for several). `T`
//!   implements `PolydatSetup`. `ctx` first in the list,
//!   `from = (ctx, a)`, passes the node's `&BuildContext` as the
//!   setup's first argument, so the node captures its binding or
//!   its tree's resource scope at construction; `new()` then takes
//!   the context first, and the kit clones the captured `T`.
//!   A `BuildContext` argument anywhere else is refused.
//!
//! ## Returns
//!
//! A single wire type; a tuple of wire types (multi-output, named
//! by `output_names(...)`); `Value` (polymorphic); `Option<T>` for a
//! body that may answer `None` for inputs that all have a value, whose
//! node declares `may_answer_none` and whose slot kit's closure returns
//! `false` for a `None` (`SlotOp::MayAnswerNone`); when every argument
//! and the answer are one-slot carriers, the node also gets the u64
//! form that says so (`compiled_u64_maybe`), which a compiled step runs
//! with no scratch. `Option` of a tuple is a multi-output body that
//! answers `None` on every output at once (a closure's `false` marks
//! every output), and a tuple member `Option<T>` is `None` on its own
//! output alone, which no compiled form can say, so such a node runs
//! over typed values on every engine; `Result<T, E>` for a
//! body that runs once at construction and caches its value; or a
//! dynamic-output list over a `Const<Vec<C>>` argument.
//!
//! ## Attribute parameters
//!
//! - `category = <FuncCategory>` — required.
//! - `struct_name = <Ident>` — the Rust name of the node struct.
//! - `compiled_u64 = <path>` — `fn(&Node) -> CompiledU64Op`,
//!   replacing the macro's u64-buffer closure.
//! - `compiled_slot = <path>` — `fn(&Node, &[PortType]) ->
//!   CompiledSlotKit`, replacing the slot kit's closure.
//! - `compiled_members = <path>` — `fn(&Node, &[PortType], Engine) ->
//!   CompiledMembersKit`, the kit of a node that answers `None` on
//!   some outputs alone (`PolydatNode::compiled_slot_members`).
//! - `state = <path>` — per-state scratch: `scratch_layout` and
//!   `eval_in` delegate to `<path>::layout` / `<path>::eval`.
//! - `jit_constants = <path>` — `fn(&Node) -> Vec<u64>`.
//! - `validate = <path>` — a node-level check the factory runs when
//!   the node is built.
//! - `constant_inputs = <path>` — `fn(&Node, &dyn Fn(usize) ->
//!   Option<Value>) -> Result<(), ConstantInputRefusal>`, the node's
//!   rule over the wire inputs the build knows
//!   (`PolydatNode::check_constant_inputs`).
//! - `decompose = <path>` — `fn(&Node) -> DecomposedGraph`, emitting
//!   `impl FusedNode`.
//! - `simd = "<node>"`, `simd_total` — an exact register-typed
//!   implementation of the scalar function.
//! - `accepts_none` — the node takes a `None` input itself.
//! - `propagates_none` — a node with a `Value` argument answers `None`
//!   for a `None` input, as a typed one does.
//! - `purity = <Purity>`, `identity = <expr>`,
//!   `commutativity = <Commutativity>`, `variadic_min = <int>`.
//! - `output_names(a, b, ...)` — the ports of a tuple return.
//! - `same_type(a, b, ...)` — `Value` arguments that take one type,
//!   the first one's.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote};
use syn::{
    FnArg, Ident, ItemFn, Meta, Pat, ReturnType, Token, Type, parse::Parser, parse_macro_input,
    punctuated::Punctuated,
};

/// `#[polydat_node]` — derive a polydat node from a typed Rust
/// function signature.
///
/// See the crate docs for the argument and return shapes the
/// macro accepts.
///
/// ## Attribute parameters
///
/// - `category = <ident>` — the polydat `FuncCategory` variant
///   the node belongs to (`Comparison`, `Math`, `String`, etc.).
///   Required; there is no default. `Uncategorised` is refused: it
///   is where a listing puts a broken overload registration.
/// - `struct_name = <Ident>` — the Rust name of the generated node
///   struct. Defaults to the function name in PascalCase, so a node
///   `fn geo_cell` produces `struct GeoCell`; set this when that name
///   is already taken, typically by the value type the node returns.
///   The DSL name is always the function name.
/// - `simd = "<node-name>"` declares an exact, lane-independent
///   register-typed implementation of the scalar function.
/// - `simd_total` certifies that the declared SIMD implementation is defined
///   for the complete scalar input domain. It requires `simd`.
/// - `accepts_none` declares that the node takes a `None` input itself
///   (none_semantics.md Rule 2) where its argument types do not already
///   say so. An `Option<T>` wire and a single `Value` wire declare it
///   by their types; a variadic `&[Value]` does not, since most
///   variadic nodes answer `None` for a `None` input, and one that
///   writes something for it (a tile's render writes `null`) says so
///   with this flag.
/// - `propagates_none` declares that a node with a `Value` argument
///   answers `None` for a `None` input without running (Rule 1), as a
///   node with typed arguments does: the `Value` is any present value,
///   never an absent one. `json_text` is such a node, since the text of
///   no value is no text, not the empty string.
/// - `same_type(a, b, ...)` declares that the named `Value` arguments
///   take one port type, the type of the first of them in the
///   signature. A `Value` argument's port is otherwise typed by the wire
///   that feeds it; a later one named here is declared with the first
///   one's type instead, so the assembler adapts a wire of another type
///   to it through the catalog or refuses the program
///   (type_system.md §6.1), and `new()` takes no type of its own for
///   it. A node whose `Value` return may be any of these arguments,
///   such as `default_or`, declares it so that what it answers is of
///   its output's type.
#[proc_macro_attribute]
pub fn polydat_node(attr: TokenStream, item: TokenStream) -> TokenStream {
    let func = parse_macro_input!(item as ItemFn);

    let attrs = match parse_attrs(attr.into()) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error().into(),
    };

    match generate(func, attrs) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Parsed `#[polydat_node(...)]` attribute parameters.
struct NodeAttrs {
    /// `FuncCategory` variant name — required (no default).
    /// Forcing the operator to declare the category keeps the
    /// `describe` / help / categorization surface coherent.
    category: Ident,
    /// Override path for `compiled_u64()`. When
    /// set, the macro emits `compiled_u64(&self) -> Some(<path>(self))`
    /// instead of building the closure from the body. Free-fn
    /// signature: `fn(&Node) -> CompiledU64Op`, so setup-derived
    /// state on the node is reachable. Escape hatch for hand-tuned
    /// SIMD / FFI / unusual carriers.
    compiled_u64_override: Option<syn::ExprPath>,
    /// `validate = <path>`: a node-level check the factory runs when
    /// the node is built.
    validate_fn: Option<syn::ExprPath>,
    /// Override path for `compiled_slot()`. When set, the macro emits
    /// `compiled_slot(&self, wire_types) -> Some(<path>(self,
    /// wire_types))` instead of the slot kit's closure. Free-fn
    /// signature: `fn(&Node, &[PortType]) -> CompiledSlotKit`. For a
    /// node whose closure reads its slots as borrowed views.
    compiled_slot_override: Option<syn::ExprPath>,
    /// `compiled_members = <path>`: the kit of a node that answers
    /// `None` on some outputs alone. Free-fn signature: `fn(&Node,
    /// &[PortType], Engine) -> CompiledMembersKit`. Macro emits
    /// `compiled_slot_members(&self, wire_types, engine) ->
    /// Some(<path>(self, wire_types, engine))`.
    compiled_members: Option<syn::ExprPath>,
    /// Override path for `jit_constants()`.
    /// Free-fn signature: `fn(&Node) -> Vec<u64>`. Macro emits
    /// `jit_constants(&self) -> <path>(self)`.
    jit_constants_override: Option<syn::ExprPath>,
    /// `constant_inputs = <path>`: the node's rule over the wire
    /// inputs the build knows. Free-fn signature: `fn(&Node, &dyn
    /// Fn(usize) -> Option<Value>) -> Result<(), ConstantInputRefusal>`.
    /// Macro emits `check_constant_inputs(&self, constant) ->
    /// <path>(self, constant)`.
    constant_inputs: Option<syn::ExprPath>,
    /// `state = <path>`: the node keeps state of its own per
    /// evaluating kernel state (axiom S3: storage belongs to the
    /// state, never to the shared node). The macro emits
    /// `scratch_layout` delegating to `<path>::layout(&self)` and
    /// `eval_in` delegating to `<path>::eval(&self, scratch, inputs,
    /// outputs)`; the plain `eval` stays the body over fresh scratch.
    state: Option<syn::ExprPath>,
    /// `decompose = path`. When set, the
    /// macro emits `impl FusedNode for <Struct>` whose
    /// `decomposed(&self)` delegates to the named free function.
    /// Free-fn signature: `fn(&Self) -> DecomposedGraph`. The
    /// fusion compiler reaches the equivalent unfused subgraph
    /// through this path. Operators with bespoke fusion logic
    /// can still `impl FusedNode` by hand alongside the macro
    /// emission — the attribute is the canonical sugar for the
    /// "decompose by calling one free fn" case.
    decompose: Option<syn::ExprPath>,
    /// Declared `Purity` (Pure / SideChannel /
    /// Nondeterministic). Defaults to `Pure` (the trait
    /// default). Macro emits `fn purity(&self) -> Purity::<expr>`
    /// when present.
    ///
    /// Two attribute forms recognized:
    ///
    /// - `purity = Nondeterministic` (path) — emits `Purity::Nondeterministic`.
    /// - `purity = SideChannel(LogBuffer)` (call) — emits the
    ///   struct-variant form `Purity::SideChannel { sink:
    ///   SideChannelSink::LogBuffer }`. The call-form variant
    ///   makes the struct-variant inline attribute parse-able
    ///   (Rust attribute grammar doesn't accept inline `{ ... }`
    ///   struct literals as attribute values).
    purity: Option<syn::Expr>,
    /// DSL name of an exact, lane-wise register implementation.
    simd: Option<syn::LitStr>,
    /// Declares the SIMD variant total over the scalar input domain. Without
    /// this flag the variant remains usable only after range/error proof.
    simd_total: bool,
    /// The node takes a `None` input itself, whatever its argument
    /// types say.
    accepts_none: bool,
    /// The node answers `None` for a `None` input (none_semantics.md
    /// Rule 1) although it has a `Value` argument, which would
    /// otherwise declare that it takes one itself.
    propagates_none: bool,
    /// Variadic node identity value (the result
    /// when called with zero inputs). Emitted into
    /// `FuncSig.identity: Option<u64>`. Declared by variadic
    /// numeric reductions whose answer for no inputs is their
    /// identity (sum=0, product=1). A reduction with no answer for
    /// no inputs (min, max) declares `variadic_min = 1` instead, and
    /// one whose empty answer is not a number (str_concat yields "")
    /// declares neither.
    identity: Option<syn::Expr>,
    /// `Commutativity` variant. Defaults to
    /// `Positional`. Variadic reductions typically pass
    /// `AllCommutative` (sum/product/min/max all hold regardless
    /// of input order).
    commutativity: Option<Ident>,
    /// Minimum required wire count for variadic
    /// nodes (pairs under the split-halves shape). Defaults to 0
    /// (callable with zero inputs). The generated build refuses a
    /// call with fewer, and the `FuncSig` advertises it as
    /// `Arity::VariadicWires { min_wires }`.
    variadic_min: Option<syn::LitInt>,
    /// Names for the elements of a tuple
    /// return type, paired positionally with the tuple
    /// elements. Defaults to `out_0`, `out_1`, ... when
    /// absent. Length must match tuple arity — operator gets a
    /// compile error otherwise.
    output_names: Option<Vec<Ident>>,
    /// `Value` arguments that take one port type, the first one's
    /// (`same_type(a, b, ...)`).
    same_type: Option<Vec<Ident>>,
    /// Rust name for the generated node struct. Defaults to the
    /// function name in PascalCase; set it when that name would
    /// collide with a type the operator already has in scope,
    /// such as a `ReflectedValue` type the node produces.
    struct_name: Option<Ident>,
}

fn parse_attrs(attr: TokenStream2) -> syn::Result<NodeAttrs> {
    if attr.is_empty() {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            "#[polydat_node] requires `category = <FuncCategory variant>`. \
             Example: #[polydat_node(category = Comparison)]",
        ));
    }

    let parser = Punctuated::<Meta, Token![,]>::parse_terminated;
    let items = parser.parse2(attr)?;

    let mut category: Option<Ident> = None;
    let mut compiled_u64_override: Option<syn::ExprPath> = None;
    let mut state: Option<syn::ExprPath> = None;
    // A node-level `validate = <path>`: checked by the factory when
    // the node is built, so a rule that no single parameter can state
    // — a relation between two of them — is enforced once and on every
    // engine, rather than from a body that native code never runs.
    let mut validate_fn: Option<syn::ExprPath> = None;
    let mut compiled_slot_override: Option<syn::ExprPath> = None;
    let mut compiled_members: Option<syn::ExprPath> = None;
    let mut jit_constants_override: Option<syn::ExprPath> = None;
    let mut constant_inputs: Option<syn::ExprPath> = None;
    let mut decompose: Option<syn::ExprPath> = None;
    let mut purity: Option<syn::Expr> = None;
    let mut simd: Option<syn::LitStr> = None;
    let mut simd_total = false;
    let mut accepts_none = false;
    let mut propagates_none = false;
    let mut identity: Option<syn::Expr> = None;
    let mut commutativity: Option<Ident> = None;
    let mut variadic_min: Option<syn::LitInt> = None;
    let mut output_names: Option<Vec<Ident>> = None;
    let mut same_type: Option<Vec<Ident>> = None;
    let mut struct_name: Option<Ident> = None;

    for item in items {
        match item {
            Meta::Path(p) => {
                let key = p
                    .get_ident()
                    .ok_or_else(|| {
                        syn::Error::new_spanned(
                            &p,
                            "#[polydat_node] flag keys must be bare identifiers",
                        )
                    })?
                    .clone();
                match key.to_string().as_str() {
                    "simd_total" => {
                        simd_total = true;
                    }
                    "accepts_none" => {
                        accepts_none = true;
                    }
                    "propagates_none" => {
                        propagates_none = true;
                    }
                    other => {
                        return Err(syn::Error::new_spanned(
                            &key,
                            format!(
                                "#[polydat_node] does not recognize flag `{other}`. \
                                 Flags: `simd_total`, `accepts_none`, `propagates_none`.",
                            ),
                        ));
                    }
                }
            }
            Meta::NameValue(nv) => {
                let key = nv
                    .path
                    .get_ident()
                    .ok_or_else(|| {
                        syn::Error::new_spanned(
                            &nv.path,
                            "#[polydat_node] parameter keys must be bare identifiers",
                        )
                    })?
                    .clone();
                match key.to_string().as_str() {
                    "category" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`category` value must be a bare identifier \
                                 (a polydat `FuncCategory` variant name).",
                            ));
                        };
                        let ident = p
                            .path
                            .get_ident()
                            .ok_or_else(|| {
                                syn::Error::new_spanned(
                                    &nv.value,
                                    "`category` value must be a single identifier.",
                                )
                            })?
                            .clone();
                        // `Uncategorised` is where a listing puts an
                        // overload whose first form is not registered;
                        // a node that had it would be indistinguishable.
                        if ident == "Uncategorised" {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`Uncategorised` lists broken overload registrations; \
                                 name the category the node belongs to.",
                            ));
                        }
                        category = Some(ident);
                    }
                    "compiled_u64" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`compiled_u64` value must be a path to a free \
                                 function with signature `fn(&Node) -> CompiledU64Op`.",
                            ));
                        };
                        compiled_u64_override = Some(p.clone());
                    }
                    "state" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`state` value must be a path to a module with \
                                 `layout(&Node) -> Vec<ScratchElem>` and \
                                 `eval(&Node, &mut [ScratchBuf], &[Value], &mut [Value])`.",
                            ));
                        };
                        state = Some(p.clone());
                    }
                    "validate" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`validate` value must be a path to a free function \
                                 with signature \
                                 `fn(&str, &[ConstArg]) -> Result<(), String>`.",
                            ));
                        };
                        validate_fn = Some(p.clone());
                    }
                    "compiled_slot" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`compiled_slot` value must be a path to a free \
                                 function with signature \
                                 `fn(&Node, &[PortType]) -> CompiledSlotKit`.",
                            ));
                        };
                        compiled_slot_override = Some(p.clone());
                    }
                    "compiled_members" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`compiled_members` value must be a path to a free \
                                 function with signature \
                                 `fn(&Node, &[PortType], Engine) -> CompiledMembersKit`.",
                            ));
                        };
                        compiled_members = Some(p.clone());
                    }
                    "jit_constants" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`jit_constants` value must be a path to a free \
                                 function with signature `fn(&Node) -> Vec<u64>`.",
                            ));
                        };
                        jit_constants_override = Some(p.clone());
                    }
                    "constant_inputs" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`constant_inputs` value must be a path to a free \
                                 function with signature `fn(&Node, &dyn Fn(usize) -> \
                                 Option<Value>) -> Result<(), ConstantInputRefusal>`.",
                            ));
                        };
                        constant_inputs = Some(p.clone());
                    }
                    "decompose" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`decompose` value must be a path to a free \
                                 function with signature \
                                 `fn(&Self) -> DecomposedGraph`.",
                            ));
                        };
                        decompose = Some(p.clone());
                    }
                    "purity" => {
                        // Accept either:
                        //   purity = Nondeterministic         (path)
                        //   purity = SideChannel(LogBuffer)   (call)
                        // The codegen dispatches on the shape.
                        match &nv.value {
                            syn::Expr::Path(_) | syn::Expr::Call(_) => {
                                purity = Some(nv.value.clone());
                            }
                            _ => {
                                return Err(syn::Error::new_spanned(
                                    &nv.value,
                                    "`purity` value must be a Purity variant: \
                                     `Pure`, `Nondeterministic`, or \
                                     `SideChannel(<sink>)` where `<sink>` is a \
                                     `SideChannelSink` variant ident.",
                                ));
                            }
                        }
                    }
                    "simd" => {
                        let syn::Expr::Lit(syn::ExprLit {
                            lit: syn::Lit::Str(name),
                            ..
                        }) = &nv.value
                        else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`simd` value must be the string name of a register-typed node.",
                            ));
                        };
                        simd = Some(name.clone());
                    }
                    "identity" => {
                        // Variadic identity element.
                        // Any constant-evaluable expression is fine.
                        identity = Some(nv.value.clone());
                    }
                    "commutativity" => {
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`commutativity` value must be a `Commutativity` \
                                 variant ident (Positional / AllCommutative / ...).",
                            ));
                        };
                        commutativity = Some(
                            p.path
                                .get_ident()
                                .ok_or_else(|| {
                                    syn::Error::new_spanned(
                                        &nv.value,
                                        "`commutativity` value must be a single identifier.",
                                    )
                                })?
                                .clone(),
                        );
                    }
                    "variadic_min" => {
                        let syn::Expr::Lit(syn::ExprLit {
                            lit: syn::Lit::Int(n),
                            ..
                        }) = &nv.value
                        else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`variadic_min` value must be an integer literal.",
                            ));
                        };
                        variadic_min = Some(n.clone());
                    }
                    "struct_name" => {
                        // The generated Rust struct is named after the
                        // function in PascalCase by default; a host whose
                        // module already has a type of that name picks
                        // another one here. The DSL name is unchanged.
                        let syn::Expr::Path(p) = &nv.value else {
                            return Err(syn::Error::new_spanned(
                                &nv.value,
                                "`struct_name` value must be a bare identifier, \
                                 e.g. `struct_name = GeoCellNode`.",
                            ));
                        };
                        struct_name = Some(p.path.get_ident()
                            .ok_or_else(|| syn::Error::new_spanned(
                                &nv.value,
                                "`struct_name` value must be a single identifier, not a path.",
                            ))?
                            .clone());
                    }
                    other => {
                        return Err(syn::Error::new_spanned(
                            &key,
                            format!(
                                "#[polydat_node] does not recognize parameter `{other}`. \
                                 Registration: `category = <FuncCategory>`, \
                                 `struct_name = <Ident>`. \
                                 Engines: `compiled_u64 = <path>`, \
                                 `compiled_slot = <path>`, `compiled_members = <path>`, \
                                 `state = <path>`, \
                                 `jit_constants = <path>`, `decompose = <path>`, \
                                 `simd = \"<node>\"`, `simd_total`. \
                                 Validation: `validate = <path>`, `constant_inputs = <path>`. \
                                 Semantics: `purity = <Purity>`, `identity = <expr>`, \
                                 `commutativity = <Commutativity>`, `variadic_min = <int>`. \
                                 Shapes: `output_names(...)`, `same_type(...)`.",
                            ),
                        ));
                    }
                }
            }
            Meta::List(list) => {
                let key = list
                    .path
                    .get_ident()
                    .ok_or_else(|| {
                        syn::Error::new_spanned(
                            &list.path,
                            "#[polydat_node] list-form keys must be bare identifiers",
                        )
                    })?
                    .clone();
                match key.to_string().as_str() {
                    "output_names" => {
                        let names: Punctuated<Ident, Token![,]> =
                            list.parse_args_with(Punctuated::parse_terminated)?;
                        if names.is_empty() {
                            return Err(syn::Error::new_spanned(
                                &list,
                                "`output_names(...)` requires at least one name.",
                            ));
                        }
                        output_names = Some(names.into_iter().collect());
                    }
                    "same_type" => {
                        let names: Punctuated<Ident, Token![,]> =
                            list.parse_args_with(Punctuated::parse_terminated)?;
                        if names.len() < 2 {
                            return Err(syn::Error::new_spanned(
                                &list,
                                "`same_type(...)` names at least two `Value` arguments.",
                            ));
                        }
                        same_type = Some(names.into_iter().collect());
                    }
                    other => {
                        return Err(syn::Error::new_spanned(
                            &key,
                            format!(
                                "#[polydat_node] does not recognize list-form key `{other}`. \
                                 Recognised: `output_names(...)`, `same_type(...)`.",
                            ),
                        ));
                    }
                }
            }
        }
    }

    let category = category.ok_or_else(|| {
        syn::Error::new(
            proc_macro2::Span::call_site(),
            "#[polydat_node] requires `category = <FuncCategory variant>`.",
        )
    })?;

    if simd_total && simd.is_none() {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            "`simd_total` requires `simd = \"<register node>\"`.",
        ));
    }

    Ok(NodeAttrs {
        category,
        compiled_u64_override,
        compiled_slot_override,
        compiled_members,
        validate_fn,
        jit_constants_override,
        constant_inputs,
        state,
        decompose,
        purity,
        simd,
        simd_total,
        accepts_none,
        propagates_none,
        identity,
        commutativity,
        variadic_min,
        output_names,
        same_type,
        struct_name,
    })
}

/// One classified function argument. Drives every downstream
/// piece of the generated output: NodeMeta slot, FuncSig
/// param, struct field (for consts), build closure const
/// extraction, eval-time wrapper construction.
struct ClassifiedArg {
    name: syn::Ident,
    /// Original Rust type from the function signature.
    declared_ty: Type,
    /// Whether the arg was declared as `Const<T>`.
    kind: ArgKind,
    /// For const args: optional default value expression parsed
    /// from `#[poly_default(VAL)]`. Present → the const is
    /// optional in FuncSig and the build closure falls back to
    /// the default when the consts slice doesn't supply one.
    default_value: Option<syn::Expr>,
    /// `#[constraint(<Variant>)]`, if the argument declared one. The
    /// variant name maps to `ConstConstraint::*`. On a wire arg the
    /// emitted `Port` carries the constraint so strict-wire mode can
    /// auto-insert upstream assertion nodes; on a const arg it lands
    /// in the parameter's `ParamSpec`.
    constraint: Option<syn::Expr>,
    /// A polymorphic wire declared `DeclaredValue`: the body reads the
    /// value with the port type the node was built with for it, and
    /// the port is never an untyped reader.
    reads_declared: bool,
    /// `#[poly_build("why")]`: a constant the program's code is made
    /// from, which has to be known when the program is built, with the
    /// reason a late value's refusal gives. Without it a constant is a
    /// state constant (polydat_grammar.md §8).
    build_only: Option<syn::LitStr>,
    /// `#[poly_function("fn(vec_f64) -> f64")]`: the function type a
    /// `Const<&NodeFunction>` parameter takes (`ParamSpec::function`).
    function: Option<syn::LitStr>,
}

/// How a `Const` list argument asked for its elements: borrowed from
/// the node's own field, or cloned out of it for each evaluation.
#[derive(Clone, Copy, PartialEq)]
enum ListForm {
    /// `Const<&[C]>` — a borrow, free per evaluation.
    Borrowed,
    /// `Const<Vec<C>>` — an owned clone, the older spelling.
    Owned,
}
#[derive(Clone)]
enum ArgKind {
    Wire,
    Const(ConstShape),
    /// `Const<Vec<C>>` workload-list const.
    /// Inner ConstShape gives the element type (u64/f64/bool/Str).
    /// The macro emits ONE ParamSpec in the FuncSig with the
    /// inner element's slot type, sets `Arity::VariadicConsts`,
    /// and at build time collects every matching ConstArg from
    /// the tail of `consts[..]` into a `Vec<inner>` field.
    ///
    /// The flag is how the body asked for the list. `Const<&[C]>`
    /// borrows the field, which costs nothing per evaluation and is
    /// what the borrowed string shape `Const<&str>` already does;
    /// `Const<Vec<C>>` clones it, which is an allocation per
    /// evaluation of a list that never changes after construction.
    /// Both are accepted and the owned one is the older spelling.
    ConstVec(ConstShape, ListForm),
    /// `&T` argument with `#[poly_const(<fn_path>, from = <arg>)]`.
    /// Generates a struct field of type `T`, computed once in
    /// `new()` by calling `<fn_path>(<source>)` where `<source>`
    /// is the field-access expression for the named `from` arg.
    /// Boxed: `SetupSpec` is ~424 bytes, dwarfing the other
    /// variants — indirection keeps `ArgKind` small.
    Setup(Box<SetupSpec>),
    /// `Value` argument. Polymorphic wire whose
    /// port type is resolved at construction (`new()` takes a
    /// runtime `PortType`). Body sees a cloned `Value`, with no
    /// conversion, or for a `DeclaredValue` argument
    /// (`ClassifiedArg::reads_declared`) the value with that type.
    /// Triggers `OutputType::SameAsInput(<this idx>)` when the
    /// return type is also `Value`.
    PolyWire,
    /// `&[T]` argument (variadic wire). Construction
    /// is runtime-arity (`new(n_wires)`); the macro emits N wire
    /// slots, an `Arity::VariadicWires { min_wires }` FuncSig
    /// entry, and a `variadic_ctor` thunk that builds with `n`
    /// at compile time.
    Variadic(VariadicElement),
}

/// Element type of a `&[T]` variadic arg. Determines the
/// per-element port type, whether the node stays JIT-eligible,
/// and how `eval()` materialises the slice for the body call.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VariadicElement {
    /// `Variadic<u64>` — every wire a `u64`. Spelled through the
    /// wrapper because `&[u64]` is the `VecU64` list wire.
    U64,
    /// `Variadic<bool>` — every wire a `bool`. Spelled through the
    /// wrapper because `&[bool]` is the `VecBool` list wire.
    Bool,
    /// `Variadic<i64>` — every wire a signed integer, read as its
    /// `i64`. Spelled through the wrapper because `&[i64]` is the
    /// `VecI64` vector wire.
    I64,
    /// `Variadic<f64>` — every wire a float, read as its `f64`.
    /// Spelled through the wrapper because `&[f64]` is the `VecF64`
    /// vector wire.
    F64,
    BorrowedStr,
    OwnedString,
    /// `&[Value]` — polymorphic per-element type. The body sees
    /// each element as the polydat runtime carrier; type
    /// inspection / coercion is the body's responsibility.
    Value,
    /// `&[DeclaredValue]` — polymorphic per-element type, each element
    /// handed to the body with the type of the wire that feeds it
    /// (`derive_support::DeclaredValue`), as a `DeclaredValue` argument
    /// is: an `f32` or `f16` arrives as its bit pattern beside the type
    /// that says how to read it, not widened. The node keeps the wire
    /// types it was built with, so it has no arity-only constructor.
    DeclaredValue,
}

impl VariadicElement {
    fn port_type_tokens(self) -> TokenStream2 {
        // A `Value` variadic's per-slot type is nominal: the slot is
        // marked `accepts_any_type`, so the assembler reads the wire
        // and inserts nothing, and the body dispatches on the `Value`
        // variant itself. `Str` is the spelling of the placeholder,
        // not a claim about the wire.
        match self {
            VariadicElement::U64 => quote!(polydat::ast::PortType::U64),
            VariadicElement::Bool => quote!(polydat::ast::PortType::Bool),
            VariadicElement::I64 => quote!(polydat::ast::PortType::I64),
            VariadicElement::F64 => quote!(polydat::ast::PortType::F64),
            VariadicElement::BorrowedStr => quote!(polydat::ast::PortType::Str),
            VariadicElement::OwnedString => quote!(polydat::ast::PortType::Str),
            VariadicElement::Value | VariadicElement::DeclaredValue => {
                quote!(polydat::ast::PortType::Str)
            }
        }
    }

    /// The body's argument over `slice`, the elements read: the slice
    /// itself, or for an `i64` or `f64` element the
    /// `derive_support::Variadic` wrapper the argument is spelled with.
    fn body_view(self, slice: TokenStream2) -> TokenStream2 {
        match self {
            VariadicElement::U64
            | VariadicElement::Bool
            | VariadicElement::I64
            | VariadicElement::F64 => {
                quote!(polydat::derive_support::Variadic(#slice))
            }
            _ => quote!(#slice),
        }
    }

    /// The body's argument over `words`, a slice of the slot words the
    /// variadic's wires ride, read in place, when every element is one
    /// whole word read as it is: `u64` itself, and `i64` and `f64`
    /// through `derive_support::words_as_i64` and `words_as_f64`. A
    /// compiled step then hands the body its arguments with no copy
    /// and no allocation, whatever the arity. `None` for an element
    /// that is converted from its word (`bool`) or spans a pair
    /// (`&str`, `String`, `Value`).
    fn words_view(self, words: TokenStream2) -> Option<TokenStream2> {
        match self {
            VariadicElement::U64 => Some(self.body_view(quote!(#words))),
            VariadicElement::I64 => {
                Some(self.body_view(quote!(polydat::derive_support::words_as_i64(#words))))
            }
            VariadicElement::F64 => {
                Some(self.body_view(quote!(polydat::derive_support::words_as_f64(#words))))
            }
            _ => None,
        }
    }

    /// Expression that converts a single `&Value` to the body's
    /// element type. Used to build the per-call slice in eval().
    fn extract_from_value(self) -> TokenStream2 {
        match self {
            VariadicElement::U64 => quote!(|v: &polydat::ast::Value| v.as_u64()),
            VariadicElement::Bool => quote!(|v: &polydat::ast::Value| v.as_bool()),
            VariadicElement::I64 => quote!(|v: &polydat::ast::Value| v.as_i64()),
            VariadicElement::F64 => quote!(|v: &polydat::ast::Value| v.as_f64()),
            VariadicElement::BorrowedStr => quote!(|v: &polydat::ast::Value| v.as_str()),
            VariadicElement::OwnedString => {
                quote!(|v: &polydat::ast::Value| v.as_str().to_string())
            }
            VariadicElement::Value => quote!(|v: &polydat::ast::Value| v.clone()),
            VariadicElement::DeclaredValue => {
                unreachable!("a `DeclaredValue` list is read with its wire types")
            }
        }
    }
}

#[derive(Clone)]
struct SetupSpec {
    /// `T` — the type the field stores (inner type of `&T`).
    inner_ty: Type,
    /// Operator-provided constructor path, e.g.
    /// `ParsedPattern::from_pattern`.
    setup_fn: syn::Expr,
    /// Names of the const args whose field-values are passed to
    /// `setup_fn`. Empty when declared as `from = ()` — the
    /// setup fn takes no arguments and captures session-static
    /// state (env, system clock, etc.). Length 1 for the common
    /// single-source case (`from = ident`); length N for
    /// multi-source `from = (a, b, c)`.
    source_args: Vec<syn::Ident>,
    /// The `ctx` that `from` names first, when it does: the setup fn
    /// takes the node's `&BuildContext` before the consts, and `new()`
    /// takes it as its first parameter. The call passes this ident, so
    /// a setup fn of the wrong type is reported at the `from` list.
    /// `ctx` is not in `source_args`.
    ctx: Option<syn::Ident>,
}

impl SetupSpec {
    /// Whether the setup reads the build context.
    fn takes_ctx(&self) -> bool {
        self.ctx.is_some()
    }
}

/// The name a `from` list gives the node's build context.
const CTX_SOURCE: &str = "ctx";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstShape {
    U64,
    F64,
    Bool,
    Str,
    /// `Const<Arc<T>>` — a value the compiler built, carried as
    /// [`ConstArg::Opaque`] and downcast to `T` at construction. The
    /// concrete `T` comes from the argument's declared type, so this
    /// variant carries none and the enum stays `Copy`.
    Opaque,
    /// `Const<&NodeFunction>` — a parameter that takes a function
    /// (`#[poly_function("fn(vec_f64) -> f64")]`, module_system.md §8):
    /// the function the compiler built from the program's argument,
    /// carried as [`ConstArg::Opaque`], or the name a string literal
    /// gives.
    Function,
}

impl ConstShape {
    /// Token stream for the `SlotType::Const*` variant.
    fn slot_type_tokens(self) -> TokenStream2 {
        match self {
            ConstShape::U64 => quote!(polydat::ast::SlotType::ConstU64),
            ConstShape::F64 => quote!(polydat::ast::SlotType::ConstF64),
            ConstShape::Bool => quote!(polydat::ast::SlotType::ConstBool),
            ConstShape::Str => quote!(polydat::ast::SlotType::ConstStr),
            // An opaque const has no literal form, so it is not a
            // const slot on the node's meta; the assembler and the
            // JIT walkers see the wires and nothing else.
            ConstShape::Opaque => quote!(polydat::ast::SlotType::ConstStr),
            // A function, or a name written as a string.
            ConstShape::Function => quote!(polydat::ast::SlotType::ConstStr),
        }
    }

    /// Token stream for the struct field type that stores the
    /// captured const value. `Const<&str>` → `String` (owned
    /// backing store). Other shapes are Copy and stored
    /// directly.
    fn field_type_tokens(self, opaque: Option<&Type>) -> TokenStream2 {
        match self {
            ConstShape::U64 => quote!(u64),
            ConstShape::F64 => quote!(f64),
            ConstShape::Bool => quote!(bool),
            ConstShape::Str => quote!(String),
            ConstShape::Opaque => {
                let t = opaque.expect("an opaque const names its type");
                quote!(std::sync::Arc<#t>)
            }
            ConstShape::Function => quote!(polydat::derive_support::NodeFunction),
        }
    }

    /// Token stream that extracts a value from a `ConstArg`.
    /// `c` is the `ConstArg` binding in scope at the call site and
    /// `param` the parameter's name. A constant of another kind
    /// returns the build's error, naming the function, the parameter,
    /// its type and the literal, from the enclosing build closure: the
    /// node is never built from a value made up for it.
    fn extract_from_const_arg(
        self,
        c: TokenStream2,
        param: &str,
        opaque: Option<&Type>,
    ) -> TokenStream2 {
        let read = |accessor: TokenStream2, slot: TokenStream2| {
            quote!(match #c.#accessor() {
                Some(v) => v,
                None => return Some(Err(format!(
                    "bad constant {}: {}",
                    name,
                    #c.mismatch(#param, #slot)
                ))),
            })
        };
        match self {
            ConstShape::U64 => read(quote!(as_u64), self.slot_type_tokens()),
            ConstShape::F64 => read(quote!(as_f64), self.slot_type_tokens()),
            ConstShape::Bool => read(quote!(as_bool), self.slot_type_tokens()),
            ConstShape::Str => {
                let s = read(quote!(as_str), self.slot_type_tokens());
                quote!(#s.to_string())
            }
            ConstShape::Opaque => {
                let t = opaque.expect("an opaque const names its type");
                quote!(match #c.as_opaque::<#t>() {
                    Some(v) => v,
                    None => return Some(Err(format!(
                        "{}: expected a compiler-built {} for this argument",
                        name,
                        std::any::type_name::<#t>()
                    ))),
                })
            }
            ConstShape::Function => {
                let slot = self.slot_type_tokens();
                quote!(match polydat::derive_support::NodeFunction::from_const_arg(#c) {
                    Some(v) => v,
                    None => return Some(Err(format!(
                        "bad constant {}: {}",
                        name,
                        #c.mismatch(#param, #slot)
                    ))),
                })
            }
        }
    }

    /// Token stream that wraps a struct-field expression as
    /// `Const<T>` for handoff into the user's function body.
    /// `field_ref` is the borrow / value expression for the
    /// stored field (e.g. `&self.pattern` or `self.seed`).
    fn wrap_as_const(self, field_ref: TokenStream2) -> TokenStream2 {
        match self {
            ConstShape::U64 => quote!(polydat::derive_support::Const(#field_ref)),
            ConstShape::F64 => quote!(polydat::derive_support::Const(#field_ref)),
            ConstShape::Bool => quote!(polydat::derive_support::Const(#field_ref)),
            ConstShape::Str => quote!(polydat::derive_support::Const(#field_ref.as_str())),
            ConstShape::Opaque => quote!(polydat::derive_support::Const(#field_ref.clone())),
            ConstShape::Function => quote!(polydat::derive_support::Const(&#field_ref)),
        }
    }
}

/// Primitive types that fit the JIT u64 buffer.
/// A node is Phase-2 eligible iff every wire arg / const arg /
/// return type maps to a `JitType` and no `#[poly_const]` setup arg
/// is declared (setup carries non-primitive derived state).
#[derive(Clone, Copy, PartialEq, Eq)]
enum JitType {
    U64,
    I64,
    F64,
    Bool,
    // Narrow widths (alignment §8.1): each rides the u64 slot per
    // its Wire storage convention — unsigned zero-extended, signed
    // sign-extended (through the i64 carrier), floats bit-stuffed.
    // The variant carries enough width information for the buffer
    // read/write tokens to emit the exact narrowing/widening casts.
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
    F32,
    F16,
    // Two-slot values (alignment §8.4 layer 1): 128-bit integers
    // and register words ride two consecutive u64 slots in
    // little-endian limb order, reconstructed through
    // `polydat::ast::Bits128`.
    U128,
    I128,
    RegRaw,
    RegI8x16,
    RegI16x8,
    RegI32x4,
    RegI64x2,
    RegF16x8,
    RegF32x4,
    RegF64x2,
}

impl JitType {
    /// Buffer slots this carrier occupies (alignment §8.4 layer
    /// 1): 1 for everything riding a single u64; 2 for 128-bit
    /// values (limb pairs).
    fn width(self) -> usize {
        match self {
            JitType::U128
            | JitType::I128
            | JitType::RegRaw
            | JitType::RegI8x16
            | JitType::RegI16x8
            | JitType::RegI32x4
            | JitType::RegI64x2
            | JitType::RegF16x8
            | JitType::RegF32x4
            | JitType::RegF64x2 => 2,
            _ => 1,
        }
    }

    /// Tokens reading a typed value from the Phase-2 u64 buffer
    /// at slot offset `idx` (the prefix sum of the widths of all
    /// preceding wire args). f64/bool are bit-reinterpreted from
    /// the u64 carrier (the buffer-level convention shared with
    /// every existing hand-written `compiled_u64`); two-slot
    /// values reassemble through `Bits128`.
    fn read_from_u64_buffer(self, idx: usize) -> TokenStream2 {
        let i = syn::Index::from(idx);
        let i1 = syn::Index::from(idx + 1);
        let limbs = quote!(polydat::ast::Bits128([inputs[#i], inputs[#i1]]));
        match self {
            JitType::U64 => quote!(inputs[#i]),
            JitType::I64 => quote!(inputs[#i] as i64),
            JitType::F64 => quote!(f64::from_bits(inputs[#i])),
            JitType::Bool => quote!(inputs[#i] != 0),
            JitType::U8 => quote!(inputs[#i] as u8),
            JitType::U16 => quote!(inputs[#i] as u16),
            JitType::U32 => quote!(inputs[#i] as u32),
            JitType::I8 => quote!((inputs[#i] as i64) as i8),
            JitType::I16 => quote!((inputs[#i] as i64) as i16),
            JitType::I32 => quote!((inputs[#i] as i64) as i32),
            JitType::F32 => quote!(f32::from_bits(inputs[#i] as u32)),
            JitType::F16 => quote!(polydat::half::f16::from_bits(inputs[#i] as u16)),
            JitType::U128 => quote!((#limbs).as_u128()),
            JitType::I128 => quote!((#limbs).as_i128()),
            JitType::RegRaw => limbs,
            JitType::RegI8x16 => quote!((#limbs).lanes_i8()),
            JitType::RegI16x8 => quote!((#limbs).lanes_i16()),
            JitType::RegI32x4 => quote!((#limbs).lanes_i32()),
            JitType::RegI64x2 => quote!((#limbs).lanes_i64()),
            JitType::RegF16x8 => quote!((#limbs).lanes_f16()),
            JitType::RegF32x4 => quote!((#limbs).lanes_f32()),
            JitType::RegF64x2 => quote!((#limbs).lanes_f64()),
        }
    }

    /// Tokens writing a typed value into the Phase-2 u64 output
    /// buffer at slot offset `base`. Inverse of the read.
    fn write_to_u64_buffer_at(self, base: usize, result: TokenStream2) -> TokenStream2 {
        let o = syn::Index::from(base);
        let o1 = syn::Index::from(base + 1);
        let write_limbs = |from: TokenStream2| {
            quote! {{
                let __limbs = #from;
                outputs[#o] = __limbs.0[0];
                outputs[#o1] = __limbs.0[1];
            }}
        };
        match self {
            JitType::U64 => quote!(outputs[#o] = #result;),
            JitType::I64 => quote!(outputs[#o] = (#result) as u64;),
            JitType::F64 => quote!(outputs[#o] = (#result).to_bits();),
            JitType::Bool => quote!(outputs[#o] = if #result { 1 } else { 0 };),
            JitType::U8 | JitType::U16 | JitType::U32 => quote!(outputs[#o] = (#result) as u64;),
            JitType::I8 | JitType::I16 | JitType::I32 => {
                quote!(outputs[#o] = ((#result) as i64) as u64;)
            }
            JitType::F32 => quote!(outputs[#o] = (#result).to_bits() as u64;),
            JitType::F16 => quote!(outputs[#o] = (#result).to_bits() as u64;),
            JitType::U128 => write_limbs(quote!(polydat::ast::Bits128::from_u128(#result))),
            JitType::I128 => write_limbs(quote!(polydat::ast::Bits128::from_i128(#result))),
            JitType::RegRaw => write_limbs(quote!(#result)),
            JitType::RegI8x16 => write_limbs(quote!(polydat::ast::Bits128::from_lanes_i8(#result))),
            JitType::RegI16x8 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_i16(#result)))
            }
            JitType::RegI32x4 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_i32(#result)))
            }
            JitType::RegI64x2 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_i64(#result)))
            }
            JitType::RegF16x8 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_f16(#result)))
            }
            JitType::RegF32x4 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_f32(#result)))
            }
            JitType::RegF64x2 => {
                write_limbs(quote!(polydat::ast::Bits128::from_lanes_f64(#result)))
            }
        }
    }

    /// Single-return write at offset 0.
    fn write_to_u64_buffer(self, result: TokenStream2) -> TokenStream2 {
        self.write_to_u64_buffer_at(0, result)
    }

    /// Tokens encoding the captured Copy value of a const field
    /// as a `u64` for `jit_constants()` (Phase-3 classifier).
    fn const_field_as_u64(self, field_ref: TokenStream2) -> TokenStream2 {
        match self {
            JitType::U64 => quote!(#field_ref),
            JitType::I64 => quote!((#field_ref) as u64),
            JitType::F64 => quote!((#field_ref).to_bits()),
            JitType::Bool => quote!(if #field_ref { 1 } else { 0 }),
            JitType::U8 | JitType::U16 | JitType::U32 => quote!((#field_ref) as u64),
            JitType::I8 | JitType::I16 | JitType::I32 => quote!(((#field_ref) as i64) as u64),
            JitType::F32 | JitType::F16 => quote!((#field_ref).to_bits() as u64),
            // ConstShape has no 128-bit / register forms, so these
            // never appear in const position.
            JitType::U128
            | JitType::I128
            | JitType::RegRaw
            | JitType::RegI8x16
            | JitType::RegI16x8
            | JitType::RegI32x4
            | JitType::RegI64x2
            | JitType::RegF16x8
            | JitType::RegF32x4
            | JitType::RegF64x2 => {
                unreachable!("128-bit/register types have no const shape")
            }
        }
    }
}

/// A `#[poly_default(...)]` expression as the literal a program writes:
/// `4u64` is `4`, `100.0f64` is `100.0`, `-1.5` is `-1.5`, and a string
/// keeps its quotes. `None` for an expression that is not a literal.
fn program_literal(e: &syn::Expr) -> Option<String> {
    match e {
        syn::Expr::Lit(l) => match &l.lit {
            syn::Lit::Int(i) => Some(i.base10_digits().to_string()),
            syn::Lit::Float(f) => {
                let d = f.base10_digits();
                // The program reads a number without a point as an
                // integer, so a float default keeps one.
                Some(if d.contains(['.', 'e', 'E']) {
                    d.to_string()
                } else {
                    format!("{d}.0")
                })
            }
            syn::Lit::Str(s) => Some(format!("{:?}", s.value())),
            // A `Const<bool>` takes the literal `true` or `false`, as a
            // program writes it (polydat_grammar.md §2.6).
            syn::Lit::Bool(b) => Some(b.value.to_string()),
            _ => None,
        },
        syn::Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
            program_literal(&u.expr).map(|v| format!("-{v}"))
        }
        // A list, the default of a wire of a list type: `[]`, `[1, 2]`.
        syn::Expr::Array(a) => a
            .elems
            .iter()
            .map(program_literal)
            .collect::<Option<Vec<_>>>()
            .map(|elems| format!("[{}]", elems.join(", "))),
        syn::Expr::Group(g) => program_literal(&g.expr),
        syn::Expr::Paren(p) => program_literal(&p.expr),
        _ => None,
    }
}

/// Map a `ConstShape` to its JIT-compatible primitive carrier,
/// or `None` if the shape can't live in the u64 buffer.
fn const_shape_to_jit_type(s: ConstShape) -> Option<JitType> {
    match s {
        ConstShape::U64 => Some(JitType::U64),
        ConstShape::F64 => Some(JitType::F64),
        ConstShape::Bool => Some(JitType::Bool),
        // A string constant never rides the buffer: the kits capture
        // it by clone, and native lowerings read it from the node.
        // Nor does a compiler-built value, which is an `Arc` the node
        // holds rather than bits.
        ConstShape::Str | ConstShape::Opaque | ConstShape::Function => None,
    }
}

/// Map a wire arg's declared Rust type to its JIT carrier, or
/// `None` for types that can't fit in the buffer.
fn wire_type_to_jit_type(ty: &Type) -> Option<JitType> {
    // type_to_string joins every token with a space, and a token
    // may itself be a bracketed group (`& [u8]`, `half : : f16`,
    // `[ f32 ; 4 ]`), so every form compares whitespace-stripped.
    // The two-slot types ride limb pairs per alignment §8.4 layer 1.
    let flat: String = type_to_string(ty).split_whitespace().collect();
    match flat.as_str() {
        "u64" => Some(JitType::U64),
        "i64" => Some(JitType::I64),
        "f64" => Some(JitType::F64),
        "bool" => Some(JitType::Bool),
        "u8" => Some(JitType::U8),
        "u16" => Some(JitType::U16),
        "u32" => Some(JitType::U32),
        "i8" => Some(JitType::I8),
        "i16" => Some(JitType::I16),
        "i32" => Some(JitType::I32),
        "f32" => Some(JitType::F32),
        "u128" => Some(JitType::U128),
        "i128" => Some(JitType::I128),
        "half::f16" | "f16" => Some(JitType::F16),
        "Bits128" | "crate::ast::Bits128" | "polydat::ast::Bits128" | "ast::Bits128" => {
            Some(JitType::RegRaw)
        }
        "[i8;16]" => Some(JitType::RegI8x16),
        "[i16;8]" => Some(JitType::RegI16x8),
        "[i32;4]" => Some(JitType::RegI32x4),
        "[i64;2]" => Some(JitType::RegI64x2),
        "[half::f16;8]" | "[f16;8]" => Some(JitType::RegF16x8),
        "[f32;4]" => Some(JitType::RegF32x4),
        "[f64;2]" => Some(JitType::RegF64x2),
        _ => None,
    }
}

/// The `T` of an `Option<T>` argument, by its last path segment.
fn option_inner(ty: &Type) -> Option<&Type> {
    generic_inner(ty, "Option")
}

/// The `T` of a `Config<T>` argument, by its last path segment.
fn config_inner(ty: &Type) -> Option<&Type> {
    generic_inner(ty, "Config")
}

fn generic_inner<'a>(ty: &'a Type, wrapper: &str) -> Option<&'a Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != wrapper {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}

/// Detect `Const<T>` in arg-type position. Returns `Some(shape)`
/// for recognized inner types; `None` for bare types (wire) or
/// unrecognized shapes. The recognition is structural — matches
/// the last segment of the path as `Const` with a single
/// generic argument resolving to a primitive type the macro
/// supports.
fn classify_type(ty: &Type) -> Option<ConstShape> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "Const" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let inner = args.args.iter().find_map(|a| {
        if let syn::GenericArgument::Type(t) = a {
            Some(t)
        } else {
            None
        }
    })?;
    let s = type_to_string(inner);
    match s.as_str() {
        "u64" => Some(ConstShape::U64),
        "f64" => Some(ConstShape::F64),
        "bool" => Some(ConstShape::Bool),
        "& str" | "&str" => Some(ConstShape::Str),
        // `Const<Arc<T>>` — a value the compiler built and hands the
        // node as it is, rather than a literal the source wrote. The
        // concrete `T` is read from the declared type where it is
        // needed; the shape itself carries no type so it stays `Copy`
        // with the rest.
        _ if is_generic_named(inner, "Arc") => Some(ConstShape::Opaque),
        // `Const<&NodeFunction>`, however `NodeFunction` is qualified:
        // the body borrows the node's function, as `Const<&str>`
        // borrows its string, so a call clones nothing.
        _ if matches!(inner, Type::Reference(r) if matches!(&*r.elem, Type::Path(p) if p.path.segments.last().is_some_and(|l| l.ident == "NodeFunction"))) => {
            Some(ConstShape::Function)
        }
        _ => None,
    }
}

/// The `T` of a `Const<Arc<T>>` argument's declared type.
fn opaque_inner_type(ty: &Type) -> Option<Type> {
    let Type::Path(p) = ty else { return None };
    let last = p.path.segments.last()?;
    if last.ident != "Const" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let inner = args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t),
        _ => None,
    })?;
    let Type::Path(arc) = inner else { return None };
    let arc_last = arc.path.segments.last()?;
    if arc_last.ident != "Arc" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(arc_args) = &arc_last.arguments else {
        return None;
    };
    arc_args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t.clone()),
        _ => None,
    })
}

/// Detect `Const<Vec<T>>` in arg position.
/// Returns the inner element shape on match. Distinct path
/// from [`classify_type`]: the macro recognises the variadic-
/// const shape before the scalar `Const<T>` shape, so a
/// signature using `Const<Vec<u64>>` doesn't get misclassified.
fn classify_const_vec(ty: &Type) -> Option<(ConstShape, ListForm)> {
    // Outer must be Const<...>.
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "Const" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    let inner = args.args.iter().find_map(|a| {
        if let syn::GenericArgument::Type(t) = a {
            Some(t)
        } else {
            None
        }
    })?;
    // Inner is `&[X]`, the borrowed list, or `Vec<X>`, the owned one.
    if let syn::Type::Reference(r) = inner
        && let syn::Type::Slice(slice) = r.elem.as_ref()
    {
        return const_shape_of(&slice.elem).map(|s| (s, ListForm::Borrowed));
    }
    let syn::Type::Path(vp) = inner else {
        return None;
    };
    let vlast = vp.path.segments.last()?;
    if vlast.ident != "Vec" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(vargs) = &vlast.arguments else {
        return None;
    };
    let velem = vargs.args.iter().find_map(|a| {
        if let syn::GenericArgument::Type(t) = a {
            Some(t)
        } else {
            None
        }
    })?;
    const_shape_of(velem).map(|s| (s, ListForm::Owned))
}

/// The element shape of a const list, from the element type as
/// written. Shared by the borrowed and owned spellings so the two
/// accept exactly the same element types.
fn const_shape_of(elem: &Type) -> Option<ConstShape> {
    match type_to_string(elem).as_str() {
        "u64" => Some(ConstShape::U64),
        "f64" => Some(ConstShape::F64),
        "bool" => Some(ConstShape::Bool),
        "String" => Some(ConstShape::Str),
        "& str" | "&str" => Some(ConstShape::Str),
        _ => None,
    }
}

/// Dynamic-output shape — detect
/// `DynamicOutputs<T>` in return position. Returns the inner
/// element type `T` on match. The macro pairs this with the
/// function's `Const<Vec<C>>` arg to compute the output port
/// count at construction time.
fn classify_dynamic_outputs(ty: &Type) -> Option<Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "DynamicOutputs" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| {
        if let syn::GenericArgument::Type(t) = a {
            Some(t.clone())
        } else {
            None
        }
    })
}

/// Extract a `#[poly_function("fn(T, …) -> T")]` attribute: the function
/// type a `Const<&NodeFunction>` parameter takes, as program text.
fn parse_poly_function(attrs: &[syn::Attribute]) -> syn::Result<Option<syn::LitStr>> {
    for attr in attrs {
        if !attr.path().is_ident("poly_function") {
            continue;
        }
        let ty: syn::LitStr = attr.parse_args().map_err(|_| {
            syn::Error::new_spanned(
                attr,
                "#[poly_function(\"fn(T, …) -> T\")] names the function type the parameter \
                 takes, as a string",
            )
        })?;
        return Ok(Some(ty));
    }
    Ok(None)
}

/// Extract a `#[poly_build("why")]` attribute: a constant that has to be
/// known when the program is built, and the reason a late value's
/// refusal names.
fn parse_poly_build(attrs: &[syn::Attribute]) -> syn::Result<Option<syn::LitStr>> {
    for attr in attrs {
        if !attr.path().is_ident("poly_build") {
            continue;
        }
        let why: syn::LitStr = attr.parse_args().map_err(|_| {
            syn::Error::new_spanned(
                attr,
                "#[poly_build(\"why\")] says why the value has to be known when the program \
                 is built, as a string",
            )
        })?;
        return Ok(Some(why));
    }
    Ok(None)
}

/// Extract a `#[poly_default(EXPR)]` attribute from an arg's
/// outer attributes, if present. Returns the inner expression
/// token stream so the build closure can use it as the
/// fallback when the runtime `consts` slice is shorter than
/// the declared param list.
fn parse_poly_default(attrs: &[syn::Attribute]) -> syn::Result<Option<syn::Expr>> {
    for attr in attrs {
        if !attr.path().is_ident("poly_default") {
            continue;
        }
        let expr: syn::Expr = attr.parse_args()?;
        return Ok(Some(expr));
    }
    Ok(None)
}

/// Extract a `#[constraint(<Variant>)]` attribute, on a wire or a
/// const argument. What follows `ConstConstraint::` — a bare variant
/// such as `NonZero`, or one with fields such as
/// `RangeF64 { min: 0.0, max: 1.0 }`.
///
/// On a **wire** arg it is strict-wire metadata:
/// strict mode reads it and inserts an assertion node upstream.
///
/// On a **const** arg it lands in the parameter's `ParamSpec`, and the
/// factory checks it when the node is built, before the node exists.
/// A program with an out-of-range constant therefore fails to assemble
/// with the parameter named, rather than panicking on some later cycle
/// from inside a node body.
fn parse_constraint(attrs: &[syn::Attribute]) -> syn::Result<Option<syn::Expr>> {
    for attr in attrs {
        if !attr.path().is_ident("constraint") {
            continue;
        }
        let expr: syn::Expr = attr.parse_args()?;
        return Ok(Some(expr));
    }
    Ok(None)
}

/// Extract a `#[poly_const(<fn_expr>, from = <source>)]` attribute
/// from an arg's outer attributes, if present. Returns the
/// constructor expression and the source identifiers.
///
/// `from` accepts three shapes:
///   - `from = ()` — empty source. Setup fn takes no args;
///     captures session-static state (env, system clock).
///   - `from = ident` — single source. Setup fn called as
///     `setup_fn(ident_value)`.
///   - `from = (a, b, c)` — multi-source.
///     Setup fn called as `setup_fn(a_value, b_value, c_value)`.
///     Order matches the tuple. Each name must reference a
///     `Const<T>` arg declared in the same function signature.
fn parse_poly_const(attrs: &[syn::Attribute]) -> syn::Result<Option<(syn::Expr, Vec<syn::Ident>)>> {
    for attr in attrs {
        if !attr.path().is_ident("poly_const") {
            continue;
        }
        let parser = |input: syn::parse::ParseStream| -> syn::Result<(syn::Expr, Vec<syn::Ident>)> {
            let fn_expr: syn::Expr = input.parse()?;
            let _comma: Token![,] = input.parse()?;
            let from_kw: syn::Ident = input.parse()?;
            if from_kw != "from" {
                return Err(syn::Error::new_spanned(
                    from_kw,
                    "#[poly_const(...)] requires a `from = <source>` clause. \
                     Supported shapes: `from = ()` (empty), `from = ident` \
                     (single), `from = (a, b, c)` (multi-source).",
                ));
            }
            let _eq: Token![=] = input.parse()?;
            // Parenthesised forms: `from = ()` or `from = (a, b, c)`.
            if input.peek(syn::token::Paren) {
                let inner;
                let _paren = syn::parenthesized!(inner in input);
                if inner.is_empty() {
                    return Ok((fn_expr, Vec::new()));
                }
                let parsed: Punctuated<syn::Ident, Token![,]> =
                    Punctuated::parse_terminated(&inner)?;
                if parsed.is_empty() {
                    return Err(syn::Error::new_spanned(
                        from_kw,
                        "#[poly_const(..., from = (...))] — the parenthesised \
                         form expects a comma-separated list of source-arg \
                         identifiers, or an empty `()` for session-static \
                         setup.",
                    ));
                }
                return Ok((fn_expr, parsed.into_iter().collect()));
            }
            // Bare `from = ident` — single source.
            let source: syn::Ident = input.parse()?;
            Ok((fn_expr, vec![source]))
        };
        let parsed = attr.parse_args_with(parser)?;
        return Ok(Some(parsed));
    }
    Ok(None)
}

/// Detect `&T` for some `T` in arg-type position. Returns
/// `Some(inner_t)` on match, `None` otherwise. Used for the
/// setup-arg dispatch.
fn classify_borrowed(ty: &Type) -> Option<Type> {
    let syn::Type::Reference(r) = ty else {
        return None;
    };
    if r.mutability.is_some() {
        return None;
    }
    Some((*r.elem).clone())
}

/// Whether `ty` is the build context, by value or borrowed, however
/// its path is qualified: its last path segment is `BuildContext`.
fn names_build_context(ty: &Type) -> bool {
    let ty = match ty {
        syn::Type::Reference(r) => &*r.elem,
        other => other,
    };
    let syn::Type::Path(p) = ty else {
        return false;
    };
    p.path
        .segments
        .last()
        .is_some_and(|s| s.ident == "BuildContext")
}

/// Detect `Value` in arg-type position, for
/// polymorphic wire dispatch. Matches the last path segment
/// being `Value`, so both `Value` and `polydat::ast::Value`
/// (and any other fully-qualified path ending in `Value`) work.
fn classify_polywire(ty: &Type) -> bool {
    matches!(ty, syn::Type::Path(p) if last_segment_is(p, "Value"))
}

/// Whether `ty` is `DeclaredValue`: a polymorphic wire the body reads
/// with its resolved port type (`polydat::derive_support::DeclaredValue`).
fn classify_declared_value(ty: &Type) -> bool {
    matches!(ty, syn::Type::Path(p) if last_segment_is(p, "DeclaredValue"))
}

/// The node field holding the port type a `DeclaredValue` argument
/// was built with: `<name>_type`.
fn declared_type_field(a: &ClassifiedArg) -> Ident {
    format_ident!("{}_type", a.name)
}

/// The node field, and `new()` parameter, holding the wire types a
/// `&[DeclaredValue]` list's elements are read with, one per element.
fn declared_types_field(a: &ClassifiedArg) -> Ident {
    format_ident!("{}_types", a.name)
}

/// Structural classifier for the
/// wrapper-typed wire arg shapes. Returns the matching wire
/// kind, or `None` if the type isn't one of the recognised
/// wrapper shapes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WrapperWire {
    Bytes,
    Json,
    /// `Arc<T>` for some T that isn't `[u8]` or `serde_json::Value`.
    /// Inline-downcast in arg_bindings; inline-upcast in
    /// result_to_outputs. Handle dispatch.
    Handle,
    /// One of the ten list variants: the nine typed vectors
    /// `VecF32` / `VecI32` / `VecF64` / `VecI64` / `VecF16` / `VecI16`
    /// / `VecI8` / `VecU64` / `VecBool`, and `VecStr`, a list of
    /// `Arc<str>`. The macro emits
    /// the matching `PortType::Vec*`; the Wire impls in derive_support
    /// are autogenerated from a macro_rules! expansion per element
    /// type.
    VecF32,
    VecI32,
    VecF64,
    VecI64,
    VecF16,
    VecI16,
    VecI8,
    VecU64,
    VecBool,
    VecStr,
}

/// Whether `ty` is `Arc<str>`, however `Arc` is qualified: the element
/// of a list of strings.
fn is_arc_str(ty: &Type) -> bool {
    matches!(strip_arc(ty), Some(syn::Type::Path(p)) if p.path.is_ident("str"))
}

fn classify_wrapper_wire(ty: &Type) -> Option<WrapperWire> {
    // Typed vectors. Check first to catch
    // `Vec<f32>` etc. before they fall into Handle territory
    // (which is the catch-all for Arc<T>).
    if let Some(kind) = classify_vec_wire(ty) {
        return Some(kind);
    }

    // `Arc<[u8]>` — Arc with [u8] generic.
    if let Some(inner) = strip_arc(ty)
        && let syn::Type::Slice(slc) = inner
        && let syn::Type::Path(p) = &*slc.elem
        && p.path.is_ident("u8")
    {
        return Some(WrapperWire::Bytes);
    }
    // `Arc<serde_json::Value>` / `Arc<Value>` (last segment).
    if let Some(inner) = strip_arc(ty)
        && let syn::Type::Path(p) = inner
        && last_segment_is(p, "Value")
        && path_contains_segment(p, "serde_json")
    {
        return Some(WrapperWire::Json);
    }
    // `Arc<str>` — Str port via the dedicated Wire impl. Don't
    // route through Handle (str isn't Sized so the Handle's
    // `Value::handle<T: Sized>` constructor would reject it).
    if let Some(inner) = strip_arc(ty)
        && let syn::Type::Path(p) = inner
        && p.path.is_ident("str")
    {
        return None;
    }
    // `Arc<dyn Any + Send + Sync>` — Handle via the dedicated
    // Wire impl. Fall through to trait dispatch rather than
    // the structural Handle path (which expects a concrete
    // Arc<ConcreteT> for the downcast).
    if let Some(inner) = strip_arc(ty)
        && matches!(inner, syn::Type::TraitObject(_))
    {
        return None;
    }
    // Any other `Arc<T>` is a Handle.
    if strip_arc(ty).is_some() {
        return Some(WrapperWire::Handle);
    }
    // `Vec<u8>`.
    if let syn::Type::Path(p) = ty
        && let Some(last) = p.path.segments.last()
        && last.ident == "Vec"
        && let syn::PathArguments::AngleBracketed(args) = &last.arguments
        && let Some(syn::GenericArgument::Type(syn::Type::Path(elem))) = args.args.first()
        && elem.path.is_ident("u8")
    {
        return Some(WrapperWire::Bytes);
    }
    // `&[u8]` — borrowed bytes.
    if let syn::Type::Reference(r) = ty
        && r.mutability.is_none()
        && let syn::Type::Slice(slc) = &*r.elem
        && let syn::Type::Path(p) = &*slc.elem
        && p.path.is_ident("u8")
    {
        return Some(WrapperWire::Bytes);
    }
    // `&serde_json::Value`.
    if let syn::Type::Reference(r) = ty
        && r.mutability.is_none()
        && let syn::Type::Path(p) = &*r.elem
        && last_segment_is(p, "Value")
        && path_contains_segment(p, "serde_json")
    {
        return Some(WrapperWire::Json);
    }
    None
}

fn strip_arc(ty: &Type) -> Option<&Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "Arc" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}

fn last_segment_is(p: &syn::TypePath, name: &str) -> bool {
    p.path
        .segments
        .last()
        .map(|s| s.ident == name)
        .unwrap_or(false)
}

fn path_contains_segment(p: &syn::TypePath, name: &str) -> bool {
    p.path.segments.iter().any(|s| s.ident == name)
}

/// For a `Handle` arg, extract the inner T (the downcast target).
fn extract_handle_inner(ty: &Type) -> Option<Type> {
    strip_arc(ty).cloned()
}

/// `Option<T>` recognition. Returns `true` if the type's last
/// path segment is `Option` with a single generic argument. Used
/// to decide whether to auto-emit `accepts_none_inputs() -> true`
/// — the runtime kernel's None rule (engines.md §3.3) short-circuits `Value::None`
/// inputs on opt-in nodes; `Option<T>` wires are the canonical
/// opt-in shape.
fn is_option_arg(ty: &Type) -> bool {
    let syn::Type::Path(p) = ty else {
        return false;
    };
    let Some(last) = p.path.segments.last() else {
        return false;
    };
    if last.ident != "Option" {
        return false;
    }
    matches!(&last.arguments,
        syn::PathArguments::AngleBracketed(args)
            if args.args.iter().any(|a| matches!(a, syn::GenericArgument::Type(_))))
}

/// Borrow-shape detection. The macro
/// dispatches owned types through `<T as Wire>::extract` / `::inject`;
/// borrow shapes are recognised syntactically and emitted as
/// direct `match`-on-`Value` extraction at the eval call site.
/// This keeps the [`Wire`] trait bound at `Sized + 'static` without
/// needing lifetime parameters.
///
/// Returns the matched `Value::<Variant>(inner)` pattern and the
/// accessor expression that yields the body's expected borrow.
#[derive(Clone)]
enum BorrowWire {
    /// `&str`  → `Value::Str(arc)` → `arc.as_ref()` (`&str`).
    Str,
    /// `&[u8]` → `Value::Bytes(arc)` → `arc.as_ref()` (`&[u8]`).
    Bytes,
    /// `&serde_json::Value` → `Value::Json(j)` → `j.as_ref()`.
    Json,
    /// `&[T]` for T in {f32, i32, f64, i64, f16, i16, i8, u64, bool, Arc<str>} —
    /// typed vector borrow, a list of strings among them. Variant tracked separately so we can emit
    /// the right `Value::Vec*` arm; element type is recovered
    /// from the syntactic recognition.
    Vec(
        &'static str, /* variant name */
        TokenStream2, /* PortType expr */
    ),
}

/// `Ext<T>` for some `T`: an extension value that rides a `Ref2`
/// pair into step-owned scratch (compiled_handles.md §3) and reaches
/// the body through `Wire::extract`. The generic path handles it on
/// the interpreter; this recognizer lets the slot kit carry it too.
fn is_ext_wire(ty: &Type) -> bool {
    is_generic_named(ty, "Ext")
}

/// Whether `ty` is a path type whose last segment is `name` with
/// angle-bracketed arguments, however the path is qualified: `Ext<T>`,
/// `crate::derive_support::Ext<T>`, and `polydat::derive_support::Ext<T>`
/// all match `"Ext"`. The type is read by its syn path rather than by
/// its rendered tokens, which space a `::` as `: :`.
fn is_generic_named(ty: &Type, name: &str) -> bool {
    let Type::Path(p) = ty else { return false };
    p.qself.is_none()
        && p.path.segments.last().is_some_and(|last| {
            last.ident == name && matches!(last.arguments, syn::PathArguments::AngleBracketed(_))
        })
}

fn is_borrow_wire_shape(ty: &Type) -> Option<BorrowWire> {
    let syn::Type::Reference(r) = ty else {
        return None;
    };
    if r.mutability.is_some() {
        return None;
    }
    match &*r.elem {
        // `&str`
        syn::Type::Path(p) if p.path.is_ident("str") => Some(BorrowWire::Str),
        // `&[T]` — bytes (T=u8) and typed vectors.
        syn::Type::Slice(slc) => {
            if is_arc_str(&slc.elem) {
                return Some(BorrowWire::Vec(
                    "VecStr",
                    quote!(polydat::ast::PortType::VecStr),
                ));
            }
            if let syn::Type::Path(p) = &*slc.elem {
                if p.path.is_ident("u8") {
                    return Some(BorrowWire::Bytes);
                }
                let elem_name = p.path.segments.last()?.ident.to_string();
                let (variant, port_expr) = match elem_name.as_str() {
                    "f32" => ("VecF32", quote!(polydat::ast::PortType::VecF32)),
                    "i32" => ("VecI32", quote!(polydat::ast::PortType::VecI32)),
                    "f64" => ("VecF64", quote!(polydat::ast::PortType::VecF64)),
                    "i64" => ("VecI64", quote!(polydat::ast::PortType::VecI64)),
                    "f16" => ("VecF16", quote!(polydat::ast::PortType::VecF16)),
                    "i16" => ("VecI16", quote!(polydat::ast::PortType::VecI16)),
                    "i8" => ("VecI8", quote!(polydat::ast::PortType::VecI8)),
                    "u64" => ("VecU64", quote!(polydat::ast::PortType::VecU64)),
                    "bool" => ("VecBool", quote!(polydat::ast::PortType::VecBool)),
                    _ => return None,
                };
                return Some(BorrowWire::Vec(variant, port_expr));
            }
            None
        }
        // `&serde_json::Value` — recognise by last segment `Value`
        // alongside `serde_json` somewhere in the path.
        syn::Type::Path(p)
            if last_segment_is(p, "Value") && path_contains_segment(p, "serde_json") =>
        {
            Some(BorrowWire::Json)
        }
        _ => None,
    }
}

/// Token stream for extracting a borrow-shape wire from
/// `&inputs[idx]`. The macro emits this directly (no trait
/// dispatch) so the borrow's lifetime is bound to the eval
/// call's `&inputs` borrow naturally — no `unsafe transmute`.
fn borrow_extract_tokens(shape: BorrowWire, input_expr: TokenStream2) -> TokenStream2 {
    match shape {
        BorrowWire::Str => quote! {
            match #input_expr {
                polydat::ast::Value::Str(__arc) => __arc.as_ref(),
                __other => panic!("expected Str wire, got {__other:?}"),
            }
        },
        BorrowWire::Bytes => quote! {
            match #input_expr {
                polydat::ast::Value::Bytes(__arc) => __arc.as_ref(),
                __other => panic!("expected Bytes wire, got {__other:?}"),
            }
        },
        BorrowWire::Json => quote! {
            match #input_expr {
                polydat::ast::Value::Json(__arc) => __arc.as_ref(),
                __other => panic!("expected Json wire, got {__other:?}"),
            }
        },
        BorrowWire::Vec(variant, _port) => {
            let v = syn::Ident::new(variant, proc_macro2::Span::call_site());
            quote! {
                match #input_expr {
                    polydat::ast::Value::#v(__arc) => __arc.as_slice(),
                    __other => panic!(
                        concat!("expected ", stringify!(#v), " wire, got {:?}"),
                        __other),
                }
            }
        }
    }
}

/// Token stream for the static `PortType` of a borrow-shape wire.
fn borrow_port_type(shape: &BorrowWire) -> TokenStream2 {
    match shape {
        BorrowWire::Str => quote!(polydat::ast::PortType::Str),
        BorrowWire::Bytes => quote!(polydat::ast::PortType::Bytes),
        BorrowWire::Json => quote!(polydat::ast::PortType::Json),
        BorrowWire::Vec(_, port_expr) => port_expr.clone(),
    }
}

/// Typed-vector classifier. Recognises three
/// input shapes per element type: `SliceArc<T>`, `Vec<T>`,
/// `&[T]`, for the seven numeric elements and `Arc<str>`. The element type's last path segment selects the
/// `WrapperWire::Vec*` variant.
fn classify_vec_wire(ty: &Type) -> Option<WrapperWire> {
    // Extract the element type from whichever of the three shapes
    // matches; none matching means this is not a typed vector.
    let elem: Type = strip_vec(ty)
        .or_else(|| strip_slice_arc(ty))
        .or_else(|| strip_borrowed_slice(ty))?
        .clone();

    if is_arc_str(&elem) {
        return Some(WrapperWire::VecStr);
    }
    let syn::Type::Path(p) = &elem else {
        return None;
    };
    let last = p.path.segments.last()?;
    // f16 lives in the `half` crate, so the element path can
    // be `f16`, `half::f16`, etc. — match by last segment.
    match last.ident.to_string().as_str() {
        "f32" => Some(WrapperWire::VecF32),
        "i32" => Some(WrapperWire::VecI32),
        "f64" => Some(WrapperWire::VecF64),
        "i64" => Some(WrapperWire::VecI64),
        "f16" => Some(WrapperWire::VecF16),
        "i16" => Some(WrapperWire::VecI16),
        "i8" => Some(WrapperWire::VecI8),
        "u64" => Some(WrapperWire::VecU64),
        "bool" => Some(WrapperWire::VecBool),
        _ => None,
    }
}

fn strip_vec(ty: &Type) -> Option<&Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "Vec" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}

fn strip_slice_arc(ty: &Type) -> Option<&Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "SliceArc" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t),
        _ => None,
    })
}

fn strip_borrowed_slice(ty: &Type) -> Option<&Type> {
    let syn::Type::Reference(r) = ty else {
        return None;
    };
    if r.mutability.is_some() {
        return None;
    }
    let syn::Type::Slice(slc) = &*r.elem else {
        return None;
    };
    Some(&slc.elem)
}

/// Detect `&[T]` (variadic) in arg-type position for a string or a
/// value element, or the wrapper `Variadic<T>`
/// (`derive_support::Variadic`) for `T` one of `u64`, `bool`, `i64`
/// and `f64`, the spelling of a variadic run of those wires, since
/// `&[u64]`, `&[bool]`, `&[i64]` and `&[f64]` are list wires.
/// Returns the recognised element type for the supported primitive
/// element set; `None` otherwise (bare reference, non-slice, or
/// unsupported element type). Structural match — works regardless
/// of how the inner type is written (`Value` / `polydat::ast::Value`).
fn classify_variadic(ty: &Type) -> Option<VariadicElement> {
    if let syn::Type::Path(p) = ty
        && let Some(last) = p.path.segments.last()
        && last.ident == "Variadic"
        && let syn::PathArguments::AngleBracketed(generics) = &last.arguments
    {
        return generics.args.iter().find_map(|arg| match arg {
            syn::GenericArgument::Type(syn::Type::Path(elem)) if elem.path.is_ident("u64") => {
                Some(VariadicElement::U64)
            }
            syn::GenericArgument::Type(syn::Type::Path(elem)) if elem.path.is_ident("bool") => {
                Some(VariadicElement::Bool)
            }
            syn::GenericArgument::Type(syn::Type::Path(elem)) if elem.path.is_ident("i64") => {
                Some(VariadicElement::I64)
            }
            syn::GenericArgument::Type(syn::Type::Path(elem)) if elem.path.is_ident("f64") => {
                Some(VariadicElement::F64)
            }
            _ => None,
        });
    }
    let syn::Type::Reference(r) = ty else {
        return None;
    };
    if r.mutability.is_some() {
        return None;
    }
    let syn::Type::Slice(s) = &*r.elem else {
        return None;
    };

    // `&[&str]` — element is a Type::Reference to a path "str".
    if let syn::Type::Reference(inner_r) = &*s.elem
        && inner_r.mutability.is_none()
        && let syn::Type::Path(p) = &*inner_r.elem
        && p.path.is_ident("str")
    {
        return Some(VariadicElement::BorrowedStr);
    }

    // Bare-path element types — match by last path segment ident.
    let syn::Type::Path(p) = &*s.elem else {
        return None;
    };
    let last = p.path.segments.last()?;
    if !last.arguments.is_empty() {
        return None;
    }
    match last.ident.to_string().as_str() {
        // NOTE: `&[u64]`, `&[bool]`, `&[i64]` and `&[f64]` are
        // deliberately NOT variadic — each is its list's wire
        // (`vec_u64`, `vec_bool`, …), uniform with every lane element.
        // A variadic run of those wires is spelled `Variadic<T>`.
        "String" => Some(VariadicElement::OwnedString),
        "Value" => Some(VariadicElement::Value),
        "DeclaredValue" => Some(VariadicElement::DeclaredValue),
        _ => None,
    }
}

/// Detect `Result<T, E>` return type for
/// fallible-construction nodes. Returns `Some(T)` (the Ok type)
/// when the return is a `Result<T, _>`; `None` otherwise. Matches
/// any path ending in `Result` so both bare `Result` and fully
/// qualified `std::result::Result` work.
///
/// The Err arm is consumed for its `Into<String>` projection at
/// emission time, so we don't pin its shape here — any E that
/// satisfies `Into<String>` (including `String` itself) is fine.
fn classify_result_return(ty: &Type) -> Option<Type> {
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let last = p.path.segments.last()?;
    if last.ident != "Result" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &last.arguments else {
        return None;
    };
    // Two args expected: <Ok, Err>. Tolerate `Result<T>` (rare alias)
    // by requiring at least one type arg.
    let mut tys = args.args.iter().filter_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t.clone()),
        _ => None,
    });
    tys.next()
}

/// `Option<T>` → `Some(T)`: the value type of a body that may answer
/// `None`.
fn classify_option_return(ty: &Type) -> Option<Type> {
    if !is_option_arg(ty) {
        return None;
    }
    let syn::Type::Path(p) = ty else {
        return None;
    };
    let syn::PathArguments::AngleBracketed(args) = &p.path.segments.last()?.arguments else {
        return None;
    };
    args.args.iter().find_map(|a| match a {
        syn::GenericArgument::Type(t) => Some(t.clone()),
        _ => None,
    })
}

fn generate(func: ItemFn, attrs: NodeAttrs) -> syn::Result<TokenStream2> {
    let fn_name = &func.sig.ident;
    // Strip `r#` from raw identifiers (`fn r#mod`,
    // `fn r#type`, etc.) so the Rust struct name comes out clean.
    let fn_name_raw = fn_name.to_string();
    let rust_name_str = fn_name_raw
        .strip_prefix("r#")
        .unwrap_or(&fn_name_raw)
        .to_string();
    let struct_name = attrs
        .struct_name
        .clone()
        .unwrap_or_else(|| format_ident!("{}", to_camel_case(&rust_name_str)));
    let func_name_str = rust_name_str.clone();
    let category = &attrs.category;

    // Classify each function arg: wire or const? Reject any
    // unsupported pattern (self, complex destructuring, bare-
    // type wires the macro doesn't recognize).
    let mut args: Vec<ClassifiedArg> = Vec::new();
    for input in &func.sig.inputs {
        match input {
            FnArg::Receiver(r) => {
                return Err(syn::Error::new_spanned(
                    r,
                    "#[polydat_node] does not support `self` parameters; \
                     a node keeps state through `state = <path>` or a `#[poly_const]` setup argument.",
                ));
            }
            FnArg::Typed(pat_ty) => {
                let ident = match &*pat_ty.pat {
                    Pat::Ident(p) => p.ident.clone(),
                    other => {
                        return Err(syn::Error::new_spanned(
                            other,
                            "#[polydat_node] requires plain identifier parameters; \
                             pattern matching in argument position isn't supported.",
                        ));
                    }
                };
                let declared_ty = (*pat_ty.ty).clone();
                let default_value = parse_poly_default(&pat_ty.attrs)?;
                let setup_attr = parse_poly_const(&pat_ty.attrs)?;
                let constraint = parse_constraint(&pat_ty.attrs)?;
                let build_only = parse_poly_build(&pat_ty.attrs)?;
                let function = parse_poly_function(&pat_ty.attrs)?;
                let reads_declared = classify_declared_value(&declared_ty);
                let is_polywire = classify_polywire(&declared_ty) || reads_declared;
                let variadic_elem = classify_variadic(&declared_ty);

                // The build context reaches a node at construction,
                // through a setup; the body runs per evaluation and
                // takes no context.
                if setup_attr.is_none() && names_build_context(&declared_ty) {
                    return Err(syn::Error::new_spanned(
                        pat_ty,
                        "a node reads its build context at construction, through a setup: \
                         `#[poly_const(setup, from = ctx)] name: &T` with \
                         `fn setup(ctx: &BuildContext) -> T`. The body runs on every \
                         evaluation and takes no build context.",
                    ));
                }

                let kind = if let Some(elem) = variadic_elem {
                    if default_value.is_some() || setup_attr.is_some() || is_polywire {
                        return Err(syn::Error::new_spanned(
                            pat_ty,
                            "variadic `&[T]` args don't combine with \
                             #[poly_default(...)], #[poly_const(...)], or `Value`.",
                        ));
                    }
                    ArgKind::Variadic(elem)
                } else if is_polywire {
                    if default_value.is_some() || setup_attr.is_some() {
                        return Err(syn::Error::new_spanned(
                            pat_ty,
                            "`Value` and `DeclaredValue` args (PolyWire) don't combine with \
                             #[poly_default(...)] or #[poly_const(...)]; \
                             the runtime port type comes from the upstream wire \
                             at construction time.",
                        ));
                    }
                    ArgKind::PolyWire
                } else if let Some((setup_fn, source_args)) = setup_attr {
                    // `#[poly_const(...)]` requires `&T` arg type.
                    let inner_ty = classify_borrowed(&declared_ty).ok_or_else(|| {
                        syn::Error::new_spanned(
                            &declared_ty,
                            "#[poly_const(...)] requires the argument type to be \
                             a borrow `&T` — the macro stores the computed `T` \
                             in a struct field and hands the body a borrow each \
                             eval.",
                        )
                    })?;
                    if default_value.is_some() {
                        return Err(syn::Error::new_spanned(
                            pat_ty,
                            "#[poly_default(...)] cannot combine with \
                             #[poly_const(...)]; defaults belong on the source \
                             Const arg, not on the derived setup arg.",
                        ));
                    }
                    // `ctx` names the build context, and only as the
                    // setup fn's first argument.
                    let mut source_args = source_args;
                    let ctx = if source_args.first().is_some_and(|s| s == CTX_SOURCE) {
                        Some(source_args.remove(0))
                    } else {
                        None
                    };
                    if let Some(late) = source_args.iter().find(|s| *s == CTX_SOURCE) {
                        return Err(syn::Error::new(
                            late.span(),
                            "`ctx`, the build context, is the setup fn's first argument: \
                             write `from = (ctx, ...)` and `fn setup(ctx: &BuildContext, ...)`.",
                        ));
                    }
                    ArgKind::Setup(Box::new(SetupSpec {
                        inner_ty,
                        setup_fn,
                        source_args,
                        ctx,
                    }))
                } else if let Some(list) = classify_const_vec(&declared_ty) {
                    // `Const<Vec<C>>` variadic
                    // workload-list. `poly_default` doesn't apply
                    // (the empty list IS the default); other
                    // attributes don't compose.
                    if default_value.is_some() {
                        return Err(syn::Error::new_spanned(
                            pat_ty,
                            "#[poly_default(...)] cannot combine with \
                             `Const<Vec<C>>`; the empty Vec IS the implicit \
                             default. Use `Const<C>` with a poly_default \
                             literal for a single-value default instead.",
                        ));
                    }
                    if setup_attr.is_some() {
                        return Err(syn::Error::new_spanned(
                            pat_ty,
                            "`Const<Vec<C>>` doesn't combine with \
                             #[poly_const(...)]; route the derived state \
                             from a scalar `Const<C>` source instead.",
                        ));
                    }
                    ArgKind::ConstVec(list.0, list.1)
                } else {
                    match classify_type(&declared_ty) {
                        Some(shape) => ArgKind::Const(shape),
                        None => {
                            // A wire's default is the program text a
                            // call that leaves the wire out compiles
                            // in its place, so it is a literal.
                            if let Some(d) = &default_value
                                && program_literal(d).is_none()
                            {
                                return Err(syn::Error::new_spanned(
                                    d,
                                    "a wire's #[poly_default(...)] is the value a call that \
                                     leaves it out takes, so it is a literal a program writes: \
                                     a number, a string, `true` or `false`, or a list of them \
                                     (`[]`)",
                                ));
                            }
                            ArgKind::Wire
                        }
                    }
                };
                if build_only.is_some()
                    && !matches!(kind, ArgKind::Const(_) | ArgKind::ConstVec(..))
                {
                    return Err(syn::Error::new_spanned(
                        pat_ty,
                        "#[poly_build(\"why\")] marks a constant (`Const<T>`) that has to be known \
                         when the program is built; a wire or a setup argument is no constant",
                    ));
                }
                let takes_function = matches!(kind, ArgKind::Const(ConstShape::Function));
                if takes_function != function.is_some() {
                    return Err(syn::Error::new_spanned(
                        pat_ty,
                        "a parameter that takes a function is `Const<&NodeFunction>` with \
                         #[poly_function(\"fn(T, …) -> T\")], the function type it takes; \
                         each needs the other",
                    ));
                }
                args.push(ClassifiedArg {
                    name: ident,
                    declared_ty,
                    kind,
                    default_value,
                    constraint,
                    reads_declared,
                    build_only,
                    function,
                });
            }
        }
    }

    // `Const<Vec<C>>` consumes the tail of
    // `consts[..]` at build time, so at most one ConstVec arg is
    // allowed per node and it must be the last const arg in
    // declaration order. Validate before emission.
    {
        let const_vec_positions: Vec<usize> = args
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                if matches!(a.kind, ArgKind::ConstVec(..)) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if const_vec_positions.len() > 1 {
            return Err(syn::Error::new_spanned(
                &args[const_vec_positions[1]].declared_ty,
                "#[polydat_node] supports at most one `Const<Vec<C>>` arg \
                 per function; the variadic-const surface consumes the \
                 tail of the consts slice and a second one would have no \
                 entries to claim.",
            ));
        }
        if let Some(&pos) = const_vec_positions.first() {
            // Any Const(_) declared AFTER the ConstVec would never
            // bind (its index ≥ ConstVec's tail-start).
            for later in &args[pos + 1..] {
                if matches!(later.kind, ArgKind::Const(_)) {
                    return Err(syn::Error::new_spanned(
                        &later.declared_ty,
                        "scalar `Const<T>` arg declared after a \
                         `Const<Vec<C>>` arg is unreachable — the variadic \
                         consumes everything from its position to the end \
                         of the consts slice. Move the scalar consts BEFORE \
                         the `Const<Vec<C>>` in the function signature.",
                    ));
                }
            }
        }
    }

    // Every name a setup's `from = ...` lists is a const argument of
    // the same function: the setup runs at construction, when only
    // the consts are known.
    for a in &args {
        let ArgKind::Setup(spec) = &a.kind else {
            continue;
        };
        for src in &spec.source_args {
            let is_const = args.iter().any(|c| {
                c.name == *src && matches!(c.kind, ArgKind::Const(_) | ArgKind::ConstVec(..))
            });
            if !is_const {
                return Err(syn::Error::new(
                    src.span(),
                    format!(
                        "#[poly_const(... from = ... {src} ...)] — `{src}` is not \
                         declared as a `Const<T>` arg in the same function signature."
                    ),
                ));
            }
        }
    }

    // A setup that reads the build context makes `ctx` the first
    // parameter of `new()`, and `from` lists read `ctx` as the
    // context, so no argument of the node takes the name.
    let takes_ctx = args
        .iter()
        .any(|a| matches!(&a.kind, ArgKind::Setup(spec) if spec.takes_ctx()));
    if takes_ctx && let Some(clash) = args.iter().find(|a| a.name == CTX_SOURCE) {
        return Err(syn::Error::new(
            clash.name.span(),
            "`ctx` names the build context in a `from` list; rename this argument.",
        ));
    }

    // `same_type(a, b, ...)`: every named `Value` argument after the
    // first is declared with the first one's port type, so the port
    // type of a follower is the leader's `<leader>_type` and `new()`
    // takes no parameter of its own for it. Keyed by follower name.
    let mut same_type_leader: std::collections::HashMap<String, Ident> =
        std::collections::HashMap::new();
    if let Some(names) = &attrs.same_type {
        for name in names {
            let Some(arg) = args.iter().find(|a| a.name == *name) else {
                return Err(syn::Error::new_spanned(
                    name,
                    format!("`same_type` names `{name}`, which is not an argument"),
                ));
            };
            if !matches!(arg.kind, ArgKind::PolyWire) {
                return Err(syn::Error::new_spanned(
                    name,
                    format!(
                        "`same_type` names `{name}`, which is not a `Value` argument; \
                         only a `Value` argument's port type is resolved from its wire"
                    ),
                ));
            }
        }
        let position = |n: &Ident| args.iter().position(|a| a.name == *n).unwrap_or(0);
        let leader = names
            .iter()
            .min_by_key(|n| position(n))
            .expect("same_type has at least two names");
        let leader_type = format_ident!("{}_type", leader);
        for name in names.iter().filter(|n| *n != leader) {
            same_type_leader.insert(name.to_string(), leader_type.clone());
        }
    }
    // The `new()` parameter naming a `Value` argument's resolved port
    // type: its own `<name>_type`, or its `same_type` leader's.
    let poly_type_param = |a: &ClassifiedArg| -> Ident {
        same_type_leader
            .get(&a.name.to_string())
            .cloned()
            .unwrap_or_else(|| format_ident!("{}_type", a.name))
    };

    // Map a bare wire-arg type to a PortType expression.
    //
    // The canonical answer is `<#ty as Wire>::PORT` —
    // any owned type that impls [`Wire`] is admitted, and adding
    // a new wire type means adding one Wire impl (no macro
    // source change). Three exceptions stay structural because
    // they can't be expressed through the trait:
    //
    //   1. Borrow shapes (`&str`, `&[u8]`, `&[T]`,
    //      `&serde_json::Value`) — `Wire` is `Sized + 'static`
    //      so borrowed refs can't impl it. The macro emits the
    //      literal `PortType` here and direct `match`-on-`Value`
    //      extraction elsewhere.
    //
    //   2. `Arc<T>` Handle (non-special T) — would conflict with
    //      the concrete `Arc<[u8]>` / `Arc<serde_json::Value>`
    //      impls if expressed as a blanket. Kept as inline
    //      downcast at the extract site; port type is the static
    //      `Handle`.
    //
    //   3. PolyWire (`Value`-typed wire) — polymorphic at
    //      runtime; no static `PortType`. The `ArgKind::PolyWire`
    //      path handles this independently of `wire_port_type_for`.
    //
    // Everything else — including `Option<T>`, `Ext<T>`, and any
    // future combinator added by impl'ing `Wire` — flows through
    // trait dispatch.
    let wire_port_type_for = |ty: &Type| -> syn::Result<TokenStream2> {
        if let Some(kind) = classify_wrapper_wire(ty) {
            return Ok(match kind {
                WrapperWire::Bytes => quote!(polydat::ast::PortType::Bytes),
                WrapperWire::Json => quote!(polydat::ast::PortType::Json),
                WrapperWire::Handle => quote!(polydat::ast::PortType::Handle),
                WrapperWire::VecF32 => quote!(polydat::ast::PortType::VecF32),
                WrapperWire::VecI32 => quote!(polydat::ast::PortType::VecI32),
                WrapperWire::VecF64 => quote!(polydat::ast::PortType::VecF64),
                WrapperWire::VecI64 => quote!(polydat::ast::PortType::VecI64),
                WrapperWire::VecF16 => quote!(polydat::ast::PortType::VecF16),
                WrapperWire::VecI16 => quote!(polydat::ast::PortType::VecI16),
                WrapperWire::VecI8 => quote!(polydat::ast::PortType::VecI8),
                WrapperWire::VecU64 => quote!(polydat::ast::PortType::VecU64),
                WrapperWire::VecBool => quote!(polydat::ast::PortType::VecBool),
                WrapperWire::VecStr => quote!(polydat::ast::PortType::VecStr),
            });
        }
        if let Some(borrow) = is_borrow_wire_shape(ty) {
            return Ok(borrow_port_type(&borrow));
        }
        // Fall through to trait dispatch — `<T as Wire>::PORT` is
        // a const associated, evaluable at codegen time. Types
        // without a `Wire` impl produce a clean E0277 at the
        // function's call site, naming the missing trait bound.
        Ok(quote!(<#ty as polydat::derive_support::Wire>::PORT))
    };

    // Build the NodeMeta `ins` slot list — one entry per arg,
    // dispatched by kind. Wire args get `Slot::Wire(...)`;
    // const args get `Slot::Const { ... }` populated with the
    // captured field value at construction time.
    //
    // A `Value` argument or `&[Value]` element whose value the node
    // does not hand on as its output is an untyped reader
    // (`Port::untyped_reader`): the body reads it by its variant
    // alone. One that a `Value` return carries under its own type (the
    // first `Value` argument and its `same_type` followers, or a
    // `&[Value]` variadic when there is no `Value` argument) is a
    // passthrough and is not. Nor is a `DeclaredValue` argument, whose
    // body reads the value by the type it is declared with.
    let returns_value = match &func.sig.output {
        ReturnType::Type(_, t) => {
            let ty = classify_result_return(t).unwrap_or_else(|| (**t).clone());
            classify_polywire(&ty)
        }
        ReturnType::Default => false,
    };
    let carried_type: Option<Ident> = if returns_value {
        args.iter()
            .find(|a| matches!(a.kind, ArgKind::PolyWire))
            .map(|a| format_ident!("{}_type", a.name))
    } else {
        None
    };
    let poly_arg_is_untyped = |a: &ClassifiedArg| -> bool {
        if a.reads_declared {
            return false;
        }
        match &carried_type {
            Some(out) => poly_type_param(a) != *out,
            None => !returns_value,
        }
    };
    let variadic_value_is_untyped = !returns_value || carried_type.is_some();
    let mut slot_exprs: Vec<TokenStream2> = Vec::new();
    for a in &args {
        let name_str = a.name.to_string();
        match &a.kind {
            ArgKind::Wire => {
                let pt = wire_port_type_for(&a.declared_ty)?;
                let ty = &a.declared_ty;
                // Optional `#[constraint(Variant)]`.
                let constraint_chain = if let Some(variant) = &a.constraint {
                    quote! {
                        .with_constraint(
                            polydat::dsl::const_constraints::ConstConstraint::#variant)
                    }
                } else {
                    quote!()
                };
                // `Wire::WIRE_COST` is read
                // from the trait at codegen. Owned/non-borrow
                // wire types route here; borrow shapes don't
                // impl Wire so they get the default Data cost
                // (the WireCost::Config opt-in only applies to
                // owned types wrapped in `Config<T>`).
                let cost_chain = if is_borrow_wire_shape(ty).is_none()
                    && classify_wrapper_wire(ty) != Some(WrapperWire::Handle)
                {
                    quote! {
                        .with_cost(<#ty as polydat::derive_support::Wire>::WIRE_COST)
                    }
                } else {
                    quote!()
                };
                slot_exprs.push(quote! {
                    polydat::ast::Slot::Wire(
                        polydat::ast::Port::new(#name_str, #pt)
                            #constraint_chain
                            #cost_chain
                    )
                });
            }
            ArgKind::Const(shape) => {
                let field_name = &a.name;
                let const_value_ctor = match shape {
                    ConstShape::U64 => quote!(polydat::ast::ConstValue::U64(#field_name)),
                    ConstShape::F64 => quote!(polydat::ast::ConstValue::F64(#field_name)),
                    ConstShape::Bool => {
                        quote!(polydat::ast::ConstValue::U64(if #field_name { 1 } else { 0 }))
                    }
                    ConstShape::Str => quote!(polydat::ast::ConstValue::Str(#field_name.clone())),
                    // A compiler-built value has no literal form. Its
                    // slot names the argument and says what it is, so
                    // the meta reads honestly and no walker mistakes
                    // it for a constant it can fold.
                    ConstShape::Opaque => {
                        quote!(polydat::ast::ConstValue::Str(
                            "<compiler-built>".to_string()
                        ))
                    }
                    // The name, or the function's body: two nodes of
                    // other functions are two nodes.
                    ConstShape::Function => {
                        quote!(polydat::ast::ConstValue::Str(#field_name.shown()))
                    }
                };
                slot_exprs.push(quote! {
                    polydat::ast::Slot::Const {
                        name: #name_str.into(),
                        value: #const_value_ctor,
                    }
                });
            }
            ArgKind::Setup(_) => {
                // Setup args don't appear in NodeMeta.ins —
                // they're derived state, not declared params.
                // The source Const arg already carries the
                // introspectable value.
            }
            ArgKind::PolyWire => {
                // Port type is the `<argname>_type` parameter
                // passed to `new()`; the variable is in scope
                // because the macro emits it as a `new()` param.
                // A `same_type` follower is declared with its
                // leader's type.
                let pt_param = poly_type_param(a);
                let untyped = if poly_arg_is_untyped(a) {
                    quote!(.untyped_reader())
                } else {
                    quote!()
                };
                slot_exprs.push(quote! {
                    polydat::ast::Slot::Wire(polydat::ast::Port::new(
                        #name_str, #pt_param)#untyped)
                });
            }
            ArgKind::Variadic(_) => {
                // Variadic emits per-element slots at construction.
                // The macro generates `extend` into the slot vec
                // from a 0..n_wires loop. Each slot is named
                // `<argname>_<i>` to keep the meta diff-friendly.
                // (Handled in the new() body via a separate pass —
                // see `variadic_slot_extends` below.)
            }
            ArgKind::ConstVec(inner, _) => {
                // `Const<Vec<C>>` emits a `Slot::Const`
                // entry when the inner element has a matching
                // `ConstValue::Vec*` variant (u64, f64). This
                // makes the captured list visible to JIT slot-
                // walkers and introspection (`jit_constants_from_slots`).
                // For element types without a parallel
                // `ConstValue` variant (bool, Str), no slot is
                // emitted; the FuncSig's `Arity::VariadicConsts`
                // tracks the surface and the stored Vec<C> field
                // is the canonical storage.
                let field_name = &a.name;
                match inner {
                    ConstShape::U64 => slot_exprs.push(quote! {
                        polydat::ast::Slot::Const {
                            name: #name_str.into(),
                            value: polydat::ast::ConstValue::VecU64(#field_name.clone()),
                        }
                    }),
                    ConstShape::F64 => slot_exprs.push(quote! {
                        polydat::ast::Slot::Const {
                            name: #name_str.into(),
                            value: polydat::ast::ConstValue::VecF64(#field_name.clone()),
                        }
                    }),
                    _ => {}
                }
            }
        }
    }
    // For each variadic arg, also emit a runtime loop that
    // appends N slots to the `Slot` vec.
    let variadic_slot_extends: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                let name_str = a.name.to_string();
                let types = declared_types_field(a);
                // Each slot is declared with the type of the wire that
                // feeds it and takes the wire as it is: no adapter and
                // no widening, since the body reads each element by
                // that type.
                Some(quote! {
                    for __i in 0..n_wires {
                        ins.push(polydat::ast::Slot::Wire(
                            polydat::ast::Port::new(
                                format!("{}_{__i}", #name_str),
                                #types[__i],
                            ).any_type()));
                    }
                })
            }
            ArgKind::Variadic(elem) => {
                let name_str = a.name.to_string();
                let pt = elem.port_type_tokens();
                // A `&[Value]` variadic takes each wire as it is: the
                // body reads the `Value` variant, so an adapter into
                // the slot's nominal type would change what it sees.
                // Unless the node hands the values on as its output,
                // it reads them untyped.
                let any_type = if matches!(elem, VariadicElement::Value) {
                    if variadic_value_is_untyped {
                        quote!(.any_type().untyped_reader())
                    } else {
                        quote!(.any_type())
                    }
                } else {
                    quote!()
                };
                Some(quote! {
                    for __i in 0..n_wires {
                        ins.push(polydat::ast::Slot::Wire(
                            polydat::ast::Port::new(
                                format!("{}_{__i}", #name_str),
                                #pt,
                            )#any_type));
                    }
                })
            }
            _ => None,
        })
        .collect();

    // Build the FuncSig.params static slice — one ParamSpec
    // per declared arg (Wire and Const). Setup args don't
    // appear in the FuncSig surface — they're macro-internal
    // derived state.
    let param_specs: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| {
            let name_str = a.name.to_string();
            // Variadic args declare `required: false` — they accept
            // any count from `variadic_min` (default 0) upward.
            // `ConstVec` follows the same pattern (empty is valid).
            let required = match &a.kind {
                ArgKind::Variadic(_) | ArgKind::ConstVec(..) => false,
                _ => a.default_value.is_none(),
            };
            let slot_type = match &a.kind {
                ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_) => {
                    quote!(polydat::ast::SlotType::Wire)
                }
                ArgKind::Const(shape) => shape.slot_type_tokens(),
                ArgKind::ConstVec(inner, _) => inner.slot_type_tokens(),
                ArgKind::Setup(_) => return None,
            };
            // A declared `#[constraint(...)]` on a const argument
            // reaches the factory, which checks it when the node is
            // built. On a wire argument the same attribute is the
            // strict-wire metadata and rides on the port instead, so
            // it is not repeated here.
            let constraint = match (&a.kind, &a.constraint) {
                (ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_), _) | (_, None) => {
                    quote!(None)
                }
                (_, Some(c)) => {
                    quote!(Some(polydat::dsl::const_constraints::ConstConstraint::#c))
                }
            };
            // The example is a value a program can pass, as the field's
            // documentation says: `cycle` for a wire, the declared
            // default for a constant that has one, written as program
            // text, and empty when there is none to offer. It is never
            // the parameter's own name, which no program can pass.
            let example = match &a.kind {
                ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_) => "cycle".to_string(),
                _ => a
                    .default_value
                    .as_ref()
                    .and_then(program_literal)
                    .unwrap_or_default(),
            };
            // A constant is a state constant unless `#[poly_build]`
            // says its value has to be known when the program is built
            // (polydat_grammar.md §8).
            let const_kind = match &a.build_only {
                Some(why) => quote!(polydat::dsl::registry::ConstKind::Build(#why)),
                None => quote!(polydat::dsl::registry::ConstKind::State),
            };
            // A wire with a default: the value a call that leaves it
            // out takes, as program text.
            let wire_default = match (&a.kind, a.default_value.as_ref().and_then(program_literal)) {
                (ArgKind::Wire, Some(text)) => quote!(Some(#text)),
                _ => quote!(None),
            };
            let function = match &a.function {
                Some(ty) => quote!(Some(#ty)),
                None => quote!(None),
            };
            // `ParamSpec` is `#[non_exhaustive]`, so the spec starts from
            // its constructor and each field the signature decides is
            // set on it.
            Some(quote! {
                {
                    let mut spec = polydat::dsl::registry::ParamSpec::new(#name_str, #slot_type);
                    spec.required = #required;
                    spec.example = #example;
                    spec.constraint = #constraint;
                    spec.const_kind = #const_kind;
                    spec.wire_default = #wire_default;
                    spec.function = #function;
                    spec
                }
            })
        })
        .collect();

    // Output type. The simple case requires a concrete return
    // type (-> T); unit / unspecified isn't supported.
    let declared_ret_ty = match &func.sig.output {
        ReturnType::Default => {
            return Err(syn::Error::new_spanned(
                &func.sig,
                "#[polydat_node] requires an explicit return type; \
                 nodes always produce a value.",
            ));
        }
        ReturnType::Type(_, t) => (**t).clone(),
    };
    // A predicate's name promises a `bool` (library_catalog.md,
    // "Predicate names"): a node named `is_…`, `has_…` or `can_…`
    // answers exactly one `bool`, or `None` where it has no answer.
    if let Some(prefix) = predicate_prefix(&func_name_str) {
        let shown = quote!(#declared_ret_ty).to_string().replace(' ', "");
        if shown != "bool" && shown != "Option<bool>" {
            return Err(syn::Error::new_spanned(
                &declared_ret_ty,
                format!(
                    "`{func_name_str}` is named as a predicate (`{prefix}…`), so it answers \
                     exactly one `bool`: return `bool` or `Option<bool>`, or give a node \
                     whose answer is structured or not a `bool` a name without `{prefix}`"
                ),
            ));
        }
    }
    // Fallible construction. When the body
    // returns `Result<T, E>`, the macro treats T as the effective
    // node-output type and emits a `try_new(...) -> Result<Self,
    // String>` constructor that runs the body once at
    // construction, caches the Ok value, and propagates Err. Only
    // valid for nodes with no wire/polywire inputs — the body has
    // to be fully resolvable at construction.
    let fallible_inner_ty: Option<Type> = classify_result_return(&declared_ret_ty);
    let is_fallible = fallible_inner_ty.is_some();
    let ret_ty = fallible_inner_ty
        .clone()
        .unwrap_or_else(|| declared_ret_ty.clone());
    // A body that returns `Option<T>` answers `None` where the value it
    // computes does not exist (an index past the end, the largest of
    // nothing). The node's output is `T`'s port, and `None` is written
    // as `Value::None`; the node declares `may_answer_none`, and its
    // slot kit's closure returns `false` for a `None`
    // (`SlotOp::MayAnswerNone`), so the compiled engines run it in
    // native code and keep the `None` in their mask. A body that
    // returns `Option` of a tuple answers `None` on every output at
    // once, which is what a closure's `false` says.
    let answer_inner_ty: Option<Type> = if is_fallible {
        None
    } else {
        classify_option_return(&ret_ty)
    };
    let answers_none = answer_inner_ty.is_some();
    let ret_ty = answer_inner_ty.clone().unwrap_or(ret_ty);
    let ret_is_polywire = classify_polywire(&ret_ty);

    if is_fallible {
        // Wire / polywire / variadic inputs are not supported in
        // fallible mode: the body executes once at construction,
        // not per-eval. Const args are fine — they're all known
        // by the time `try_new` runs.
        for a in &args {
            match &a.kind {
                ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_) => {
                    return Err(syn::Error::new_spanned(
                        &a.declared_ty,
                        "fallible-construction nodes (-> Result<T, E>) must \
                         have only Const args. Wire/PolyWire/variadic inputs \
                         can't be evaluated at construction time. Use the \
                         #[poly_const(setup_fn, from = ...)] shape instead \
                         when per-eval inputs are needed.",
                    ));
                }
                ArgKind::Setup(_) | ArgKind::Const(_) | ArgKind::ConstVec(..) => {}
            }
        }
    }

    // Detect tuple-typed return for multi-output.
    let tuple_ret_elems: Option<Vec<Type>> = match &ret_ty {
        syn::Type::Tuple(t) => Some(t.elems.iter().cloned().collect()),
        _ => None,
    };
    // A tuple member `Option<T>` is `None` on its own output alone,
    // which no closure can say: the node declares `may_answer_none`, its
    // kit says no `None` (so an engine that keeps one evaluates the node
    // over typed values), and the kit fails by name where it would
    // write one, on pure native.
    let member_answers_none = tuple_ret_elems
        .as_ref()
        .is_some_and(|elems| elems.iter().any(is_option_arg));

    // Dynamic-output shape — detect `DynamicOutputs<T>`
    // return and locate the `Const<Vec<C>>` arg whose length
    // drives the output port count at construction.
    let dynamic_outputs_inner: Option<Type> = classify_dynamic_outputs(&ret_ty);
    let dynamic_outputs_count_arg: Option<syn::Ident> = if dynamic_outputs_inner.is_some() {
        let const_vec_args: Vec<&syn::Ident> = args
            .iter()
            .filter_map(|a| match &a.kind {
                ArgKind::ConstVec(..) => Some(&a.name),
                _ => None,
            })
            .collect();
        if const_vec_args.len() != 1 {
            return Err(syn::Error::new_spanned(
                &ret_ty,
                format!(
                    "`DynamicOutputs<T>` return requires exactly one \
                     `Const<Vec<C>>` arg to drive the output port count \
                     (got {}). Declare one `Const<Vec<C>>` arg whose length \
                     determines the number of output ports.",
                    const_vec_args.len(),
                ),
            ));
        }
        Some(const_vec_args[0].clone())
    } else {
        None
    };

    if tuple_ret_elems.is_some() && ret_is_polywire {
        // Type::Tuple isn't Type::Path so this is impossible, but
        // belt-and-suspenders for future return-shape changes.
        return Err(syn::Error::new_spanned(
            &ret_ty,
            "tuple return + PolyWire don't compose (SameAsInput is a \
             single-output dispatch).",
        ));
    }

    // When the return type is `Value`, the
    // output port type tracks the first PolyWire arg's runtime
    // port type (SameAsInput). Otherwise it's the primitive's
    // fixed PortType. The index is the argument's position among the
    // FuncSig's params, which leave the Setup args out.
    let first_polywire_idx: Option<usize> = args
        .iter()
        .filter(|a| !matches!(a.kind, ArgKind::Setup(_)))
        .enumerate()
        .find(|(_, a)| matches!(a.kind, ArgKind::PolyWire))
        .map(|(i, _)| i);

    // Per-output port-type token streams, indexed positionally.
    // Single-output → 1-element vec; tuple → N elements.
    let output_port_types: Vec<TokenStream2> = if let Some(elems) = &tuple_ret_elems {
        elems
            .iter()
            .map(wire_port_type_for)
            .collect::<syn::Result<Vec<_>>>()?
    } else if ret_is_polywire {
        // Prefer a singleton PolyWire arg for SameAsInput
        // dispatch; fall back to a variadic `&[Value]` arg
        // (split-halves shape) whose runtime element types
        // drive the output polymorphism. The static slot
        // gets a `PortType::U64` placeholder (assembler skips
        // type-check for these); eval enforces uniformity.
        if let Some(polywire_arg) = args.iter().find(|a| matches!(a.kind, ArgKind::PolyWire)) {
            let pt_ident = format_ident!("{}_type", polywire_arg.name);
            vec![quote!(#pt_ident)]
        } else if args
            .iter()
            .any(|a| matches!(&a.kind, ArgKind::Variadic(VariadicElement::Value)))
        {
            // The output type is the type the variadic's wires
            // carry, resolved by the assembler and handed to
            // `new()` — the same answer a `Value` argument gets.
            // A `PortType::U64` placeholder here would be read
            // downstream as a fact: a `Str` from `pick` into a `Str`
            // port would get a `U64ToString` adapter inserted between
            // them, reading the string's pointer as a number.
            vec![quote!(__variadic_out_type)]
        } else {
            return Err(syn::Error::new_spanned(
                &ret_ty,
                "function returns `Value` but has no `Value` arg — the macro \
                 needs at least one PolyWire (`Value`) arg or a `&[Value]` \
                 variadic to source the runtime port type for the output.",
            ));
        }
    } else if let Some(inner) = &dynamic_outputs_inner {
        // Single per-element port type for the dynamic case.
        // The count is determined at construction time; this
        // entry is used by the codegen as the port type each
        // output port carries.
        vec![wire_port_type_for(inner)?]
    } else {
        vec![wire_port_type_for(&ret_ty)?]
    };

    // Output names. Operator-supplied via
    // `output_names(a, b, c)`; falls back to `out_0`, `out_1`, ...
    // for tuple returns; just "output" for single returns.
    let output_names_strs: Vec<String> = match (&tuple_ret_elems, &attrs.output_names) {
        (Some(elems), Some(names)) => {
            if names.len() != elems.len() {
                return Err(syn::Error::new_spanned(
                    &ret_ty,
                    format!(
                        "tuple return has {} elements but `output_names(...)` \
                         lists {}; lengths must match.",
                        elems.len(),
                        names.len(),
                    ),
                ));
            }
            names.iter().map(|n| n.to_string()).collect()
        }
        (Some(elems), None) => (0..elems.len()).map(|i| format!("out_{i}")).collect(),
        (None, Some(names)) if names.len() != 1 => {
            return Err(syn::Error::new_spanned(
                &ret_ty,
                "single-output return doesn't accept multi-name `output_names(...)`.",
            ));
        }
        (None, Some(names)) => vec![names[0].to_string()],
        (None, None) => vec!["output".to_string()],
    };

    // FuncSig::output_port — the statically-known return port for
    // single fixed-output nodes; None for tuple / polymorphic /
    // dynamic shapes (the DSL type inference then falls back to
    // its heuristic).
    let output_port_field: TokenStream2 =
        if tuple_ret_elems.is_some() || ret_is_polywire || dynamic_outputs_inner.is_some() {
            quote!(None)
        } else {
            let pt = &output_port_types[0];
            quote!(Some(#pt))
        };

    // FuncSig::output_members — a tuple return's named, typed outputs,
    // its record type (type_system.md §8); empty for any other shape.
    let output_members_field: TokenStream2 = if tuple_ret_elems.is_some() {
        let pairs = output_names_strs
            .iter()
            .zip(&output_port_types)
            .map(|(name, pt)| quote!((#name, #pt)));
        quote!(&[ #( #pairs ),* ])
    } else {
        quote!(&[])
    };

    let output_count = if dynamic_outputs_inner.is_some() {
        0
    } else {
        output_port_types.len()
    };
    // `0` in the FuncSig signals "dynamic, determined at compile
    // time" (the FuncSig convention).
    let output_count_lit =
        syn::LitInt::new(&output_count.to_string(), proc_macro2::Span::call_site());

    // When return is `Value`, prefer SameAsInput dispatch
    // against a singleton PolyWire arg; for the split-halves
    // `&[Value]` case there's no singleton to point at, so
    // fall back to OutputType::Fixed (the static slot's
    // placeholder PortType is used and eval enforces type
    // uniformity).
    let output_type_tokens: TokenStream2 = match (ret_is_polywire, first_polywire_idx) {
        (true, Some(idx)) => {
            let i = syn::Index::from(idx);
            quote!(polydat::dsl::registry::OutputType::SameAsInput(#i))
        }
        _ => quote!(polydat::dsl::registry::OutputType::Fixed),
    };

    // Struct fields. Wire/PolyWire/Variadic → no field (arity
    // reflected in `meta.ins.len()`); Const → owned-typed field;
    // ConstVec → Vec<inner>; Setup → field of the borrowed
    // inner type; a `DeclaredValue` → `<name>_type`, the port type
    // its body reads the value with.
    let struct_fields: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::PolyWire if a.reads_declared => {
                let n = declared_type_field(a);
                let doc = format!(
                    "The port type the `{}` argument was built with, which its body reads it by.",
                    a.name
                );
                Some(quote!(#[doc = #doc] pub #n: polydat::ast::PortType))
            }
            ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                let n = declared_types_field(a);
                let doc = format!(
                    "The wire types the `{}` list was built with, one per element, which its body reads each element by.",
                    a.name
                );
                Some(quote!(#[doc = #doc] pub #n: Vec<polydat::ast::PortType>))
            }
            ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_) => None,
            ArgKind::Const(shape) => {
                let n = &a.name;
                let ft = shape.field_type_tokens(opaque_inner_type(&a.declared_ty).as_ref());
                let doc = format!("The `{n}` argument, as given at construction.");
                Some(quote!(#[doc = #doc] pub #n: #ft))
            }
            ArgKind::ConstVec(inner, _) => {
                let n = &a.name;
                let ft = inner.field_type_tokens(None);
                let doc = format!("The `{n}` arguments, as given at construction.");
                Some(quote!(#[doc = #doc] pub #n: Vec<#ft>))
            }
            ArgKind::Setup(spec) => {
                let n = &a.name;
                let ty = &spec.inner_ty;
                let doc = format!("The `{n}` value, computed once at construction.");
                Some(quote!(#[doc = #doc] pub #n: #ty))
            }
        })
        .collect();

    // `new(<polywire_types..>, <consts..>)` constructor params, in
    // declaration order. Const args contribute their owned-typed
    // value; PolyWire args contribute a `<argname>_type: PortType`
    // parameter that names the runtime port type the assembler
    // resolved for the upstream wire. Setup args are computed
    // inside new(), not parameters.
    let new_params: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Wire => None,
            ArgKind::Const(shape) => {
                let n = &a.name;
                let ft = shape.field_type_tokens(opaque_inner_type(&a.declared_ty).as_ref());
                Some(quote!(#n: #ft))
            }
            ArgKind::ConstVec(inner, _) => {
                let n = &a.name;
                let ft = inner.field_type_tokens(None);
                Some(quote!(#n: Vec<#ft>))
            }
            ArgKind::Setup(_) => None,
            ArgKind::PolyWire if same_type_leader.contains_key(&a.name.to_string()) => None,
            ArgKind::PolyWire => {
                let n = format_ident!("{}_type", a.name);
                Some(quote!(#n: polydat::ast::PortType))
            }
            // A `DeclaredValue` list takes its elements' wire types.
            ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                let n = declared_types_field(a);
                Some(quote!(#n: Vec<polydat::ast::PortType>))
            }
            // Variadic args don't add their OWN per-arg param —
            // the variadic-arity is supplied via a SINGLE
            // `n_wires: usize` parameter appended once at the end
            // (see `variadic_n_wires_param` below).
            ArgKind::Variadic(_) => None,
        })
        .collect();

    // Append a single `n_wires: usize` parameter
    // to `new()` when the function declares any variadic arg.
    // Split-halves variadic: TWO variadics in succession
    // share a single `n_wires` param (interpreted as "count per
    // half"). The macro emits 2*n_wires wire slots and slices
    // the inputs at the midpoint at eval time. Used by `pick`'s
    // `(b0,...,bN,v0,...,vN)` workload syntax (library_catalog.md
    // "`pick` — semantics").
    let has_variadic = args.iter().any(|a| matches!(a.kind, ArgKind::Variadic(_)));
    let variadic_count = args
        .iter()
        .filter(|a| matches!(a.kind, ArgKind::Variadic(_)))
        .count();
    if variadic_count > 2 {
        return Err(syn::Error::new_spanned(
            &func.sig,
            "`#[polydat_node]` supports at most two variadic `&[T]` args (split-halves shape). \
             Functions declaring more than two are not expressible in any `#[polydat_node]` shape.",
        ));
    }
    // A node's arity is either a wire list or a const list: the
    // registry's `Arity` names one, and each list takes the tail of
    // its own argument kind.
    if has_variadic
        && let Some(list) = args
            .iter()
            .find(|a| matches!(a.kind, ArgKind::ConstVec(..)))
    {
        return Err(syn::Error::new_spanned(
            &list.declared_ty,
            "a const list (`Const<&[C]>` or `Const<Vec<C>>`) does not combine with \
             a variadic `&[T]` wire list; a node's arity is one variadic kind.",
        ));
    }
    let is_split_halves = variadic_count == 2;
    if let Some(list) = args
        .iter()
        .find(|a| matches!(a.kind, ArgKind::Variadic(VariadicElement::DeclaredValue)))
        && (is_split_halves
            || args
                .iter()
                .any(|a| matches!(a.kind, ArgKind::Wire | ArgKind::PolyWire)))
    {
        return Err(syn::Error::new_spanned(
            &list.declared_ty,
            "a `&[DeclaredValue]` list is the node's only wire argument: its elements \
             are every wire the node takes, each read by its own type",
        ));
    }
    // Positional index of each Variadic arg in declaration
    // order, used by `arg_bindings` to slice `inputs` at the
    // midpoint in split-halves mode.
    let variadic_positions: std::collections::HashMap<String, usize> = args
        .iter()
        .filter(|a| matches!(a.kind, ArgKind::Variadic(_)))
        .enumerate()
        .map(|(i, a)| (a.name.to_string(), i))
        .collect();
    // A `Value` return sourced from a `&[Value]` variadic takes the
    // output's port type as a constructor parameter, resolved from
    // the wires by the build closure.
    let needs_variadic_out_type = ret_is_polywire
        && first_polywire_idx.is_none()
        && args
            .iter()
            .any(|a| matches!(&a.kind, ArgKind::Variadic(VariadicElement::Value)));
    let new_params: Vec<TokenStream2> = if has_variadic {
        let mut v = new_params;
        v.push(quote!(n_wires: usize));
        if needs_variadic_out_type {
            v.push(quote!(__variadic_out_type: polydat::ast::PortType));
        }
        v
    } else {
        new_params
    };
    // A setup that reads the build context takes it from `new()`'s
    // first parameter.
    let new_params: Vec<TokenStream2> = if takes_ctx {
        std::iter::once(quote!(ctx: &polydat::dsl::factory::BuildContext))
            .chain(new_params)
            .collect()
    } else {
        new_params
    };

    // Build a lookup from arg name → const-shape category so the
    // Setup pre-compute step can dispatch on the source's shape
    // to produce the right access expression.
    #[derive(Clone, Copy)]
    enum ConstSourceShape {
        /// Scalar `Const<u64>` / `Const<f64>` / `Const<bool>`.
        ScalarValue,
        /// `Const<&str>` / `Const<String>` — backing field is
        /// `String`; setup fn typically wants `&str`.
        ScalarStr,
        /// `Const<Vec<C>>` — backing field is `Vec<C>`; setup fn
        /// typically wants `&Vec<C>` or `&[C]`.
        VecValues,
        /// `Const<&NodeFunction>` — the setup fn takes it by
        /// reference.
        ScalarRef,
    }
    let const_shape_by_name: std::collections::HashMap<String, ConstSourceShape> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Const(ConstShape::Str) => {
                Some((a.name.to_string(), ConstSourceShape::ScalarStr))
            }
            ArgKind::Const(ConstShape::Function) => {
                Some((a.name.to_string(), ConstSourceShape::ScalarRef))
            }
            ArgKind::Const(_) => Some((a.name.to_string(), ConstSourceShape::ScalarValue)),
            ArgKind::ConstVec(..) => Some((a.name.to_string(), ConstSourceShape::VecValues)),
            _ => None,
        })
        .collect();

    // Setup pre-compute lines, emitted at the top of `new()`
    // BEFORE `Self { ... }` so they can borrow the const
    // locals before those values are moved into self.
    let setup_precomputes: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Wire
            | ArgKind::Const(_)
            | ArgKind::ConstVec(..)
            | ArgKind::PolyWire
            | ArgKind::Variadic(_) => None,
            ArgKind::Setup(spec) => {
                let n = &a.name;
                let setup_fn = &spec.setup_fn;
                // `source_args` may be empty
                // (session-static setup), single (the common
                // case), or multi (joint derivation). Per-source
                // access dispatch reads each named const's
                // shape and emits the right body-side expression.
                let mut src_exprs: Vec<TokenStream2> = Vec::new();
                let mut err: Option<TokenStream2> = None;
                for src in &spec.source_args {
                    let shape = const_shape_by_name.get(&src.to_string());
                    let expr = match shape {
                        Some(ConstSourceShape::ScalarStr) => quote!(#src.as_str()),
                        Some(ConstSourceShape::ScalarValue) => quote!(#src),
                        Some(ConstSourceShape::ScalarRef) => quote!(&#src),
                        // ConstVec source: pass a borrow of the
                        // Vec. Setup fn signatures like
                        // `fn build(w: &Vec<f64>)` or
                        // `fn build(w: &[f64])` both work via
                        // Deref / unsized coercion.
                        Some(ConstSourceShape::VecValues) => quote!(&#src),
                        None => {
                            err = Some(
                                syn::Error::new(
                                    src.span(),
                                    format!(
                                        "#[poly_const(... from = ... {src} ...)] — \
                                     `{src}` is not declared as a `Const<T>` \
                                     arg in the same function signature."
                                    ),
                                )
                                .to_compile_error(),
                            );
                            break;
                        }
                    };
                    src_exprs.push(expr);
                }
                if let Some(e) = err {
                    return Some(e);
                }
                if let Some(ctx) = &spec.ctx {
                    src_exprs.insert(0, quote!(#ctx));
                }
                let call = quote!(#setup_fn( #( #src_exprs ),* ));
                Some(quote! {
                    let #n = #call;
                })
            }
        })
        .collect();

    // Self { ... } field-init list. Const args use field-name
    // shorthand; Setup args use the local computed above; a
    // `DeclaredValue` takes its resolved port type (its own `new()`
    // parameter, or its `same_type` leader's). Other wires contribute
    // nothing (no field).
    let new_field_inits: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::PolyWire if a.reads_declared => {
                let field = declared_type_field(a);
                let param = poly_type_param(a);
                if field == param {
                    Some(quote!(#field))
                } else {
                    Some(quote!(#field: #param))
                }
            }
            ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                let n = declared_types_field(a);
                Some(quote!(#n))
            }
            ArgKind::Wire | ArgKind::PolyWire | ArgKind::Variadic(_) => None,
            ArgKind::Const(_) | ArgKind::ConstVec(..) | ArgKind::Setup(_) => {
                let n = &a.name;
                Some(quote!(#n))
            }
        })
        .collect();

    // Per-arg bindings the eval body sees. Wire args unbox via
    // FromValue; const args wrap the struct field as `Const<T>`
    // so the user's body code sees the wrapper type matching
    // its function signature.
    let mut wire_idx = 0usize;
    let arg_bindings: Vec<TokenStream2> = args
        .iter()
        .map(|a| {
            let n = &a.name;
            match &a.kind {
                ArgKind::Wire => {
                    let idx = syn::Index::from(wire_idx);
                    wire_idx += 1;
                    let ty = &a.declared_ty;
                    // Dispatch:
                    //   1. `Arc<T>` Handle (non-special T) → inline
                    //      downcast (no blanket impl works).
                    //   2. Borrow shape (`&str`, `&[u8]`, `&[T]`,
                    //      `&serde_json::Value`) → direct
                    //      `match`-on-`Value`. Lifetime is naturally
                    //      `&inputs[i]`'s; no `unsafe` transmute.
                    //   3. Otherwise → `<#ty as Wire>::extract`.
                    if classify_wrapper_wire(ty) == Some(WrapperWire::Handle) {
                        let inner = extract_handle_inner(ty)
                            .expect("Handle classification implies Arc<T> shape");
                        quote! {
                            let #n: std::sync::Arc<#inner> = match &inputs[#idx] {
                                polydat::ast::Value::Handle(arc) => arc.clone()
                                    .downcast::<#inner>()
                                    .expect("Handle type mismatch — wiring bug"),
                                other => panic!("expected Handle, got {other:?}"),
                            };
                        }
                    } else if let Some(borrow) = is_borrow_wire_shape(ty) {
                        let extract = borrow_extract_tokens(borrow, quote!(&inputs[#idx]));
                        quote! {
                            let #n = #extract;
                        }
                    } else {
                        quote! {
                            let #n = <#ty as polydat::derive_support::Wire>::extract(&inputs[#idx]);
                        }
                    }
                }
                ArgKind::Const(shape) => {
                    let wrap = shape.wrap_as_const(quote!(self.#n));
                    quote! {
                        let #n = #wrap;
                    }
                }
                ArgKind::Setup(_) => {
                    // Setup arg: body sees a borrow of the
                    // construction-time computed field. No
                    // wrapping needed — the field is the
                    // user's named type and `&T` matches the
                    // function-signature borrow.
                    quote! {
                        let #n = &self.#n;
                    }
                }
                ArgKind::PolyWire => {
                    // PolyWire — clone the
                    // `Value` directly into a local. Body sees
                    // an owned `Value`, or for a `DeclaredValue` the
                    // value with the port type the node holds for it.
                    let idx = syn::Index::from(wire_idx);
                    wire_idx += 1;
                    if a.reads_declared {
                        let field = declared_type_field(a);
                        quote! {
                            let #n = polydat::derive_support::DeclaredValue::new(
                                inputs[#idx].clone(),
                                self.#field,
                            );
                        }
                    } else {
                        quote! {
                            let #n: polydat::ast::Value = inputs[#idx].clone();
                        }
                    }
                }
                ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                    // Each element with the wire type it was built with.
                    let owned = format_ident!("__{}_owned", a.name);
                    let types = declared_types_field(a);
                    quote! {
                        let #owned: Vec<polydat::derive_support::DeclaredValue> = inputs
                            .iter()
                            .zip(self.#types.iter())
                            .map(|(__v, __t)| {
                                polydat::derive_support::DeclaredValue::new(__v.clone(), *__t)
                            })
                            .collect();
                        let #n = #owned.as_slice();
                    }
                }
                ArgKind::Variadic(elem) => {
                    // Variadic and split-halves — materialise a Vec<T> from the inputs
                    // slice (per-element extraction), then bind
                    // the body local as `&[T]`. In single-
                    // variadic mode, the slice is `inputs` (all
                    // of them after the leading wires consumed
                    // their indices). In split-halves mode, the
                    // first variadic gets `inputs[0..n_wires]`
                    // and the second gets `inputs[n_wires..]`.
                    let extractor = elem.extract_from_value();
                    let owned = format_ident!("__{}_owned", a.name);
                    // Split-halves divides `inputs` at the
                    // midpoint at eval time. `inputs.len() / 2`
                    // is the per-half count; first variadic
                    // gets the low half, second gets the high.
                    let slice_expr = if is_split_halves {
                        let pos = variadic_positions[&a.name.to_string()];
                        if pos == 0 {
                            quote!({
                                let __half = inputs.len() / 2;
                                &inputs[..__half]
                            })
                        } else {
                            quote!({
                                let __half = inputs.len() / 2;
                                &inputs[__half..]
                            })
                        }
                    } else {
                        quote!(inputs)
                    };
                    let view = elem.body_view(quote!(#owned.as_slice()));
                    quote! {
                        let #owned: Vec<_> = #slice_expr.iter().map(#extractor).collect();
                        let #n = #view;
                    }
                }
                // A const list's body view. The
                // elements live in the node's own field either way; the
                // declared type says whether the body wanted a borrow
                // of them or a copy.
                ArgKind::ConstVec(_, ListForm::Borrowed) => quote! {
                    let #n = polydat::derive_support::Const(&self.#n[..]);
                },
                ArgKind::ConstVec(_, ListForm::Owned) => quote! {
                    let #n = polydat::derive_support::Const(self.#n.clone());
                },
            }
        })
        .collect();

    // Build closure const-extraction logic. For each const arg
    // (in declaration order), pull from `consts: &[ConstArg]`
    // by index; fall back to the `poly_default` value if the
    // slice is shorter than the const arg list.
    //
    // For `ConstVec` args, collect every remaining entry from
    // `consts[i..]` into a `Vec<inner>` via the inner shape's
    // extractor — this consumes the tail of the consts slice
    // (only one ConstVec arg per function, enforced earlier).
    let mut const_idx_for_extract = 0usize;
    let const_extracts: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Wire | ArgKind::Setup(_) | ArgKind::PolyWire | ArgKind::Variadic(_) => None,
            ArgKind::Const(shape) => {
                let n = &a.name;
                let i = const_idx_for_extract;
                const_idx_for_extract += 1;
                let i_lit = syn::Index::from(i);
                let extract_present = shape.extract_from_const_arg(
                    quote!(c),
                    &n.to_string(),
                    opaque_inner_type(&a.declared_ty).as_ref(),
                );
                let fallback = match &a.default_value {
                    Some(default_expr) => {
                        // Default is an expression evaluating to
                        // the field type (`u64`, `f64`, `bool`,
                        // `String`). For Str: the expression
                        // should produce a `&str` or `String`; we
                        // call `.to_string()` to land on owned.
                        match shape {
                            ConstShape::Str => quote!((#default_expr).to_string()),
                            ConstShape::Function => {
                                quote!(polydat::derive_support::NodeFunction::named(#default_expr))
                            }
                            _ => quote!(#default_expr),
                        }
                    }
                    None => {
                        let msg = format!(
                            "missing required const arg '{n}' for function '{func_name_str}'"
                        );
                        quote!(return Some(Err(#msg.to_string())))
                    }
                };
                Some(quote! {
                    let #n: _ = match consts.get(#i_lit) {
                        Some(c) => #extract_present,
                        None => #fallback,
                    };
                })
            }
            ArgKind::ConstVec(inner, _) => {
                let n = &a.name;
                let i = const_idx_for_extract;
                // ConstVec consumes everything from index `i`
                // onward. const_idx_for_extract is intentionally
                // NOT bumped — by construction (validated below)
                // there's at most one ConstVec arg and it must be
                // the last arg, so no subsequent Const reads need
                // a higher base index.
                let i_lit = syn::LitInt::new(&i.to_string(), proc_macro2::Span::call_site());
                let extract_one = inner.extract_from_const_arg(quote!(c), &n.to_string(), None);
                Some(quote! {
                    let mut #n: Vec<_> = Vec::with_capacity(consts.len().saturating_sub(#i_lit));
                    for c in &consts[#i_lit..] {
                        #n.push(#extract_one);
                    }
                })
            }
        })
        .collect();

    // Names to pass to `Self::new(...)` from the build closure,
    // in declaration order. Const → `<name>`; PolyWire →
    // `<name>_type` (the local extracted from `wire_types`).
    let mut new_call_args: Vec<TokenStream2> = args
        .iter()
        .filter_map(|a| match &a.kind {
            ArgKind::Wire | ArgKind::Setup(_) | ArgKind::Variadic(_) => None,
            ArgKind::Const(_) | ArgKind::ConstVec(..) => {
                let n = &a.name;
                Some(quote!(#n))
            }
            ArgKind::PolyWire if same_type_leader.contains_key(&a.name.to_string()) => None,
            ArgKind::PolyWire => {
                let n = format_ident!("{}_type", a.name);
                Some(quote!(#n))
            }
        })
        .collect();
    for a in &args {
        if matches!(a.kind, ArgKind::Variadic(VariadicElement::DeclaredValue)) {
            let n = declared_types_field(a);
            new_call_args.push(quote!(#n));
        }
    }
    if has_variadic {
        new_call_args.push(quote!(n_wires));
        if needs_variadic_out_type {
            new_call_args.push(quote!(__variadic_out_type));
        }
    }
    if takes_ctx {
        new_call_args.insert(0, quote!(_ctx));
    }

    // When the function has a variadic arg, extract `n_wires`
    // from the `_wires: &[WireRef]` slice in the build closure.
    // The whole `_wires.len()` is the variadic count, halved under
    // the split-halves shape.
    let variadic_n_wires_extract: TokenStream2 = if has_variadic {
        // Split-halves: assembler hands TOTAL wires; new() takes
        // the per-half count, so divide by 2 here too (matches
        // the variadic_ctor field's `n / 2`). The two halves pair
        // by index, so an odd total has an argument with no partner:
        // the build refuses it, naming the two lists and the count.
        let n = if is_split_halves {
            let halves: Vec<String> = args
                .iter()
                .filter(|a| matches!(a.kind, ArgKind::Variadic(_)))
                .map(|a| a.name.to_string())
                .collect();
            let (first, second) = (&halves[0], &halves[1]);
            quote! {
                if _wires.len() % 2 != 0 {
                    return Some(Err(format!(
                        "'{}' takes {}/{} pairs, all the `{}` first and then as many \
                         `{}`, so an even number of arguments; it got {}, an odd total, \
                         which leaves one without its pair",
                        #func_name_str,
                        #first,
                        #second,
                        #first,
                        #second,
                        _wires.len(),
                    )));
                }
                let n_wires: usize = _wires.len() / 2;
            }
        } else {
            quote! { let n_wires: usize = _wires.len(); }
        };
        // The wires the variadic's values come from: all of them,
        // or the second half under the split-halves shape, whose
        // first half is the selectors. Their common type is the
        // output's; `eval` enforces that they agree, and reports
        // the disagreement by name when they do not.
        let out_type = if needs_variadic_out_type {
            let first = if is_split_halves {
                quote!(_wire_types.get(n_wires))
            } else {
                quote!(_wire_types.first())
            };
            quote! {
                let __variadic_out_type = #first
                    .copied()
                    .unwrap_or(polydat::ast::PortType::U64);
            }
        } else {
            quote!()
        };
        // The declared minimum (`variadic_min`, pairs under the
        // split-halves shape): a call with fewer has no answer for any
        // input, such as the least of no values, and the build refuses
        // it, naming the function, the minimum and the count.
        let min_check = match &attrs.variadic_min {
            Some(min) => {
                let one = min.base10_parse::<usize>().is_ok_and(|n| n == 1);
                let unit = match (is_split_halves, one) {
                    (true, _) => {
                        let halves: Vec<String> = args
                            .iter()
                            .filter(|a| matches!(a.kind, ArgKind::Variadic(_)))
                            .map(|a| a.name.to_string())
                            .collect();
                        let pairs = if one { "pair" } else { "pairs" };
                        format!("{}/{} {pairs}", halves[0], halves[1])
                    }
                    (false, true) => "argument".to_string(),
                    (false, false) => "arguments".to_string(),
                };
                quote! {
                    if n_wires < (#min) as usize {
                        return Some(Err(format!(
                            "`{}` takes at least {} {}, and got {}",
                            #func_name_str,
                            #min,
                            #unit,
                            n_wires,
                        )));
                    }
                }
            }
            None => quote!(),
        };
        quote! { #n #min_check #out_type }
    } else {
        quote!()
    };

    // Extract resolved PolyWire port types from
    // the `wire_types: &[PortType]` slice the assembler hands
    // the build closure. Wire/PolyWire share the same slot
    // counter (both consume a wire input position); we count
    // through args in declaration order.
    let polywire_extracts: Vec<TokenStream2> = {
        let mut wire_idx = 0usize;
        let mut out = Vec::new();
        for a in &args {
            match &a.kind {
                ArgKind::Wire => {
                    wire_idx += 1;
                }
                ArgKind::Variadic(VariadicElement::DeclaredValue) => {
                    // A `DeclaredValue` list's elements are the
                    // remaining wires, each read by its own type.
                    let n = declared_types_field(a);
                    let i = syn::Index::from(wire_idx);
                    out.push(quote! {
                        let #n: Vec<polydat::ast::PortType> =
                            _wire_types.get(#i..).map(<[_]>::to_vec).unwrap_or_default();
                    });
                }
                ArgKind::Variadic(_) => {
                    // Variadic args consume the REMAINDER of the
                    // wire slots.
                    wire_idx += 0; // no positional increment
                }
                // A `same_type` follower's port is declared with its
                // leader's type, whatever its wire carries: the
                // assembler adapts the wire to it or refuses it.
                ArgKind::PolyWire if same_type_leader.contains_key(&a.name.to_string()) => {
                    wire_idx += 1;
                }
                ArgKind::PolyWire => {
                    let pt_ident = format_ident!("{}_type", a.name);
                    let i = syn::Index::from(wire_idx);
                    let n_str = a.name.to_string();
                    let err = format!(
                        "polywire arg '{n_str}' for '{func_name_str}': assembler \
                         did not resolve a port type at wire index {wire_idx}"
                    );
                    out.push(quote! {
                        let #pt_ident: polydat::ast::PortType = match _wire_types.get(#i) {
                            Some(t) => *t,
                            None => return Some(Err(#err.to_string())),
                        };
                    });
                    wire_idx += 1;
                }
                ArgKind::Const(_) | ArgKind::ConstVec(..) | ArgKind::Setup(_) => {}
            }
        }
        out
    };

    let block = &func.block;

    // `default_resolver` emission. Each wire
    // arg's `Wire::RESOLVER` const exposes the auto-resolver
    // intent at codegen time; the cascade picks the first
    // non-None among the wire-typed args. Non-Resolved wire
    // types contribute `None` (the trait default), so this
    // collapses cleanly to a no-resolver FuncSig for the
    // overwhelming majority of nodes.
    let default_resolver_field: TokenStream2 = {
        // Borrow shapes (`&str`, `&[u8]`, ...) don't impl `Wire`,
        // and `PolyWire` is excluded by ArgKind; only the
        // owned-type wire args contribute resolver intent.
        let wire_tys: Vec<&Type> = args
            .iter()
            .filter_map(|a| match &a.kind {
                ArgKind::Wire
                    if is_borrow_wire_shape(&a.declared_ty).is_none()
                        && classify_wrapper_wire(&a.declared_ty) != Some(WrapperWire::Handle) =>
                {
                    Some(&a.declared_ty)
                }
                _ => None,
            })
            .collect();
        if wire_tys.is_empty() {
            quote!(None)
        } else {
            // Build a right-to-left match cascade so the first
            // wire arg with a Some(_) resolver wins. Each step:
            //   match <ty as Wire>::RESOLVER { Some(r) => Some(r), None => <rest> }
            let mut acc = quote!(None);
            for ty in wire_tys.iter().rev() {
                acc = quote! {
                    match <#ty as polydat::derive_support::Wire>::RESOLVER {
                        Some(__r) => Some(__r),
                        None => #acc,
                    }
                };
            }
            acc
        }
    };

    // Emit `Default` only when there are no const args AND no
    // setup args. Both require captured values to construct.
    let has_non_wire = args.iter().any(|a| !matches!(a.kind, ArgKind::Wire));
    let default_impl = if has_non_wire {
        quote!()
    } else {
        quote! {
            impl Default for #struct_name {
                fn default() -> Self { Self::new() }
            }
        }
    };

    // `#[polydat_node(decompose =
    // path)]` emits the FusedNode impl by delegating to the
    // named free function. Operators with bespoke fusion
    // logic (e.g. WeightedPick whose `decomposed()` body
    // builds a spec string) can still write their own
    // `impl FusedNode` block alongside the macro emission;
    // both compose because `decompose` is opt-in.
    let fused_node_impl: TokenStream2 = if let Some(path) = &attrs.decompose {
        quote! {
            impl polydat::compile::fusion::FusedNode for #struct_name {
                fn decomposed(&self) -> polydat::compile::fusion::DecomposedGraph {
                    #path(self)
                }
            }
        }
    } else {
        quote!()
    };

    // ── JIT eligibility + hook emission ──
    //
    // A node is Phase-2 eligible when every arg + return maps
    // to a `JitType` and no `#[poly_const]` setup arg is declared
    // (setup carries non-primitive derived state that can't fit a
    // u64 buffer). Override attributes (`compiled_u64 = ...`,
    // `jit_constants = ...`) bypass eligibility — they win
    // unconditionally.

    let has_setup = args.iter().any(|a| matches!(a.kind, ArgKind::Setup(_)));
    let ret_jit_type = wire_type_to_jit_type(&ret_ty);

    let arg_jit_types: Option<Vec<JitType>> = if has_setup {
        None
    } else {
        args.iter()
            .map(|a| match &a.kind {
                ArgKind::Wire => wire_type_to_jit_type(&a.declared_ty),
                // A const is captured by clone and never rides the
                // buffer, so its carrier is immaterial to eligibility.
                ArgKind::Const(shape) => {
                    Some(const_shape_to_jit_type(*shape).unwrap_or(JitType::U64))
                }
                // ConstVec is JIT-ineligible (the JIT u64 buffer
                // has no slot shape for a variable-length list).
                ArgKind::Setup(_) | ArgKind::PolyWire | ArgKind::ConstVec(..) => None,
                // A variadic of whole words (`Variadic<u64>`,
                // `Variadic<i64>`, `Variadic<f64>`) rides the Phase
                // 2 closure in place: the buffer is the slice, read
                // as the element (`VariadicElement::words_view`).
                // A `bool` or string variadic would need a per-call
                // copy, so it is not eligible.
                ArgKind::Variadic(elem) => match elem {
                    VariadicElement::U64 => Some(JitType::U64),
                    VariadicElement::I64 => Some(JitType::I64),
                    VariadicElement::F64 => Some(JitType::F64),
                    _ => None,
                },
            })
            .collect()
    };

    // A tuple return is JIT-eligible
    // when every element is JIT-eligible. The compiled_u64
    // closure destructures the result and writes each element
    // to its `outputs[i]` slot via the matching JitType.
    let tuple_ret_jit_types: Option<Vec<JitType>> = tuple_ret_elems.as_ref().and_then(|elems| {
        elems
            .iter()
            .map(wire_type_to_jit_type)
            .collect::<Option<Vec<_>>>()
    });

    // A body that may answer `None` takes the slot kit, whose closure
    // can say so; the u64 kit cannot.
    let jit_eligible = !is_fallible
        && !answers_none
        && arg_jit_types.is_some()
        && (ret_jit_type.is_some() || tuple_ret_jit_types.is_some());
    // A body that may answer `None` over carriers also gets the u64
    // form that can say so (`compiled_u64_maybe`), which a compiled
    // step runs in place of the slot kit; the kit stays, for native
    // code that calls it.
    let u64_maybe_eligible = !is_fallible
        && answers_none
        && arg_jit_types.is_some()
        && (ret_jit_type.is_some() || tuple_ret_jit_types.is_some());

    // ── The slot kit (`compiled_slot`): the general compiled closure
    // over the flat slot buffer, for every node the u64 kit does not
    // carry (type_system_alignment.md §8.4 layer 3; jit_boundary.md,
    // axioms S1–S10). A scalar rides its slots as in the u64 kit.
    // Every `Ref2` port rides a `(ptr, len)` pair: a typed vector, a
    // string, or a byte string as a slice of its elements, and a JSON,
    // extension, or polymorphic value as a one-element slice holding
    // the `Value`. A `Ref2` output is written into the step's own
    // scratch entry, which the kernel owns and hands the closure
    // (axiom S3), and its pair is republished on every run; a `Ref2`
    // input is read through one dereference of the pair its producer
    // published (axiom S7). A polymorphic port and a variadic decode by
    // the wire types the kernel hands the kit, and a polymorphic return
    // encodes by the node's resolved output type. A const or const
    // list is captured by clone; a setup derived from consts is
    // recomputed from the captured consts, and a session-static setup
    // or one over the build context is captured from the node by
    // clone; an `Option<T>` or `Config<T>`
    // over a carrier is the carrier's slot, wrapped.
    enum SlotArg {
        Jit(JitType),
        /// `Option<T>` over a one-slot carrier. A compiled kernel
        /// never carries `None` on a scalar slot (an unset extern is
        /// refused before the run), so the value is always present.
        Option(JitType),
        /// `Config<T>` over a carrier, the same slot wrapped, or over
        /// an owned string or byte string, copied out and wrapped.
        Config(ConfigInner),
        /// A typed vector slice, `&[T]`.
        Vec(&'static str),
        /// `&str`, or an owned `String` / `Arc<str>` copied out of
        /// the producer's bytes.
        Str {
            owned: bool,
        },
        /// `&[u8]`, or an owned `Vec<u8>` / `Arc<[u8]>` copied out.
        Bytes {
            owned: bool,
        },
        JsonRef,
        JsonArc,
        Ext,
        /// `Arc<T>` for a concrete `T`: the `Value::Handle` the pair
        /// points at, downcast to `T` as the interpreter downcasts it.
        HandleArc(Box<Type>),
        /// Any other `Wire` type, admitted only when its port is
        /// `Handle` (the kit checks `Wire::PORT` when it is built, and
        /// declines otherwise): read through `Wire::extract` from the
        /// `Value` the pair points at.
        HandleWire,
        Poly,
        Variadic(VariadicElement),
        Const(ConstShape),
        /// A const list. The form says whether the body asked to
        /// borrow the kit's own copy or to take one of its own.
        ConstVec(ListForm),
        Setup,
        /// A session-static setup (`from = ()`) or one over the build
        /// context (`from = (ctx, ...)`), captured from the node by
        /// clone: the closure sees what the node captured at
        /// construction, as the native form does through
        /// `jit_constants`.
        SetupStatic,
    }
    /// What a `Config<T>` wraps.
    #[derive(Clone, Copy)]
    enum ConfigInner {
        Jit(JitType),
        Str,
        Bytes,
    }
    /// One element of a return: a carrier, or a `Ref2` kind that
    /// takes a scratch entry of its own.
    #[derive(Clone, Copy)]
    enum SlotElem {
        Jit(JitType),
        /// An `Option<T>` member over a one-slot carrier. A slot cannot
        /// say that one output alone is `None`, so an engine that keeps
        /// `None` evaluates such a node over typed values, and the kit,
        /// which runs only where none is kept (pure native), fails by
        /// the node's name when the member is `None`.
        Maybe(JitType),
        Vec(&'static str),
        /// A `SliceArc<T>`, its elements copied into the scratch
        /// vector.
        VecShared(&'static str),
        Str,
        Bytes,
        Json,
        Ext,
        /// `Arc<T>` for a concrete `T`, written as `Value::Handle`.
        HandleArc,
        /// Any other `Wire` type whose port is `Handle`, written
        /// through `Wire::inject`; the kit checks the port when it is
        /// built. A `None` is written as the empty pair.
        HandleWire,
    }
    impl SlotElem {
        fn is_ref(self) -> bool {
            !matches!(self, SlotElem::Jit(_) | SlotElem::Maybe(_))
        }
        fn width(self) -> usize {
            match self {
                SlotElem::Jit(jt) | SlotElem::Maybe(jt) => jt.width(),
                _ => 2,
            }
        }
        fn scratch_elem(self) -> Option<TokenStream2> {
            let name = match self {
                SlotElem::Jit(_) | SlotElem::Maybe(_) => return None,
                SlotElem::Vec(e) | SlotElem::VecShared(e) => e,
                SlotElem::Str => "Str",
                SlotElem::Bytes => "Bytes",
                SlotElem::Json | SlotElem::Ext | SlotElem::HandleArc | SlotElem::HandleWire => {
                    "Value"
                }
            };
            let id = syn::Ident::new(name, proc_macro2::Span::call_site());
            Some(quote!(polydat::ast::ScratchElem::#id))
        }
    }
    enum SlotRet {
        Elem(SlotElem),
        /// A polymorphic `Value` return, encoded by the node's
        /// resolved output type.
        Poly,
        /// A tuple return: each element written by shape.
        Tuple(Vec<SlotElem>),
    }
    impl SlotRet {
        /// Whether any element takes a scratch entry.
        fn has_ref(&self) -> bool {
            match self {
                SlotRet::Elem(e) => e.is_ref(),
                SlotRet::Poly => true,
                SlotRet::Tuple(elems) => elems.iter().any(|e| e.is_ref()),
            }
        }
    }
    let owned_str_ty = |ty: &Type| -> bool {
        let flat: String = type_to_string(ty).split_whitespace().collect();
        matches!(flat.as_str(), "String" | "Arc<str>" | "std::sync::Arc<str>")
    };
    let owned_bytes_ty = |ty: &Type| -> bool {
        let flat: String = type_to_string(ty).split_whitespace().collect();
        matches!(
            flat.as_str(),
            "Vec<u8>" | "Arc<[u8]>" | "std::sync::Arc<[u8]>"
        )
    };
    let vec_ret_elem = |ty: &Type| -> Option<&'static str> {
        let flat: String = type_to_string(ty).split_whitespace().collect();
        match flat.as_str() {
            "Vec<f32>" => Some("F32"),
            "Vec<f64>" => Some("F64"),
            "Vec<half::f16>" | "Vec<f16>" => Some("F16"),
            "Vec<i8>" => Some("I8"),
            "Vec<i16>" => Some("I16"),
            "Vec<i32>" => Some("I32"),
            "Vec<i64>" => Some("I64"),
            "Vec<u64>" => Some("U64"),
            "Vec<bool>" => Some("Bool"),
            "Vec<Arc<str>>" | "Vec<std::sync::Arc<str>>" => Some("VecStr"),
            _ => None,
        }
    };
    // A shared typed vector, `SliceArc<T>`, written by copying its
    // elements into the step's scratch vector.
    let slice_arc_ret_elem = |ty: &Type| -> Option<&'static str> {
        let flat: String = type_to_string(ty).split_whitespace().collect();
        let elem = flat
            .strip_suffix('>')?
            .rsplit_once("SliceArc<")
            .map(|(_, e)| e)?;
        match elem {
            "f32" => Some("F32"),
            "f64" => Some("F64"),
            "half::f16" | "f16" => Some("F16"),
            "i8" => Some("I8"),
            "i16" => Some("I16"),
            "i32" => Some("I32"),
            "i64" => Some("I64"),
            "u64" => Some("U64"),
            "bool" => Some("Bool"),
            // `SliceArc<Arc<str>>` less its final `>`.
            "Arc<str" | "std::sync::Arc<str" => Some("VecStr"),
            _ => None,
        }
    };
    let classify_elem = |ty: &Type| -> Option<SlotElem> {
        // A member that may be `None` alone: a closure's `false` marks
        // every output `None`, never one, so it is written as its value
        // and fails where it is `None` (`SlotElem::Maybe`).
        if is_option_arg(ty) {
            return classify_option_return(ty)
                .as_ref()
                .and_then(wire_type_to_jit_type)
                .map(SlotElem::Maybe);
        }
        if classify_wrapper_wire(ty) == Some(WrapperWire::Json) {
            Some(SlotElem::Json)
        } else if classify_wrapper_wire(ty) == Some(WrapperWire::Handle) {
            Some(SlotElem::HandleArc)
        } else if is_ext_wire(ty) {
            Some(SlotElem::Ext)
        } else if let Some(e) = vec_ret_elem(ty) {
            Some(SlotElem::Vec(e))
        } else if let Some(e) = slice_arc_ret_elem(ty) {
            Some(SlotElem::VecShared(e))
        } else if owned_str_ty(ty) {
            Some(SlotElem::Str)
        } else if owned_bytes_ty(ty) {
            Some(SlotElem::Bytes)
        } else if let Some(jt) = wire_type_to_jit_type(ty) {
            Some(SlotElem::Jit(jt))
        } else if matches!(ty, Type::Path(_)) && !classify_polywire(ty) {
            Some(SlotElem::HandleWire)
        } else {
            None
        }
    };
    // The return shape the kit can write: a carrier, a `Ref2` kind, a
    // polymorphic value, or a tuple of carriers and `Ref2` kinds.
    let classify_ret_shape = || -> Option<SlotRet> {
        if ret_is_polywire {
            return Some(SlotRet::Poly);
        }
        if let Some(elems) = &tuple_ret_elems {
            let shapes: Option<Vec<SlotElem>> = elems.iter().map(classify_elem).collect();
            return shapes.map(SlotRet::Tuple);
        }
        classify_elem(&ret_ty).map(SlotRet::Elem)
    };
    let slot_plan: Option<(Vec<SlotArg>, SlotRet)> = (|| {
        if is_fallible || dynamic_outputs_inner.is_some() {
            return None;
        }
        let ret_shape = classify_ret_shape()?;
        let mut shapes = Vec::with_capacity(args.len());
        for a in &args {
            let ty = &a.declared_ty;
            let shape = match &a.kind {
                ArgKind::Wire => match is_borrow_wire_shape(ty) {
                    Some(BorrowWire::Str) => SlotArg::Str { owned: false },
                    Some(BorrowWire::Bytes) => SlotArg::Bytes { owned: false },
                    Some(BorrowWire::Json) => SlotArg::JsonRef,
                    Some(BorrowWire::Vec(variant, _)) => match variant {
                        "VecF32" => SlotArg::Vec("F32"),
                        "VecF64" => SlotArg::Vec("F64"),
                        "VecF16" => SlotArg::Vec("F16"),
                        "VecI8" => SlotArg::Vec("I8"),
                        "VecI16" => SlotArg::Vec("I16"),
                        "VecI32" => SlotArg::Vec("I32"),
                        "VecI64" => SlotArg::Vec("I64"),
                        "VecU64" => SlotArg::Vec("U64"),
                        "VecBool" => SlotArg::Vec("Bool"),
                        "VecStr" => SlotArg::Vec("VecStr"),
                        _ => return None,
                    },
                    None => {
                        if classify_wrapper_wire(ty) == Some(WrapperWire::Json) {
                            SlotArg::JsonArc
                        } else if is_ext_wire(ty) {
                            SlotArg::Ext
                        } else if owned_str_ty(ty) {
                            SlotArg::Str { owned: true }
                        } else if owned_bytes_ty(ty) {
                            SlotArg::Bytes { owned: true }
                        } else if let Some(inner) = option_inner(ty) {
                            let jt = wire_type_to_jit_type(inner)?;
                            if jt.width() != 1 {
                                return None;
                            }
                            SlotArg::Option(jt)
                        } else if let Some(inner) = config_inner(ty) {
                            SlotArg::Config(if owned_str_ty(inner) {
                                ConfigInner::Str
                            } else if owned_bytes_ty(inner) {
                                ConfigInner::Bytes
                            } else {
                                ConfigInner::Jit(wire_type_to_jit_type(inner)?)
                            })
                        } else if classify_wrapper_wire(ty) == Some(WrapperWire::Handle) {
                            SlotArg::HandleArc(Box::new(extract_handle_inner(ty)?))
                        } else if let Some(jt) = wire_type_to_jit_type(ty) {
                            SlotArg::Jit(jt)
                        } else {
                            SlotArg::HandleWire
                        }
                    }
                },
                ArgKind::PolyWire => SlotArg::Poly,
                ArgKind::Variadic(elem) => SlotArg::Variadic(*elem),
                ArgKind::Const(shape) => SlotArg::Const(*shape),
                ArgKind::ConstVec(_, form) => SlotArg::ConstVec(*form),
                ArgKind::Setup(spec) => {
                    // A setup over the build context is not a function
                    // of the consts alone, so the kit takes the node's.
                    if spec.source_args.is_empty() || spec.takes_ctx() {
                        SlotArg::SetupStatic
                    } else {
                        SlotArg::Setup
                    }
                }
            };
            shapes.push(shape);
        }
        // The u64 kit carries every node it is eligible for; this
        // kit takes the rest.
        if jit_eligible {
            return None;
        }
        Some((shapes, ret_shape))
    })();
    let slot_eligible = slot_plan.is_some();

    // A fallible body ran once at construction; its cached value is
    // what every run writes. The shape decides which kit carries it.
    let fallible_ret: Option<SlotRet> = if is_fallible {
        classify_ret_shape()
    } else {
        None
    };

    // Publish scratch entry `k`'s pair into the output slots at `o`.
    let publish = |k: usize, o: usize| -> TokenStream2 {
        let k = syn::Index::from(k);
        let o0 = syn::Index::from(o);
        let o1 = syn::Index::from(o + 1);
        quote! {
            let (__ptr, __len) = scratch[#k].ptr_len();
            outputs[#o0] = __ptr;
            outputs[#o1] = __len;
        }
    };
    // The write of one element `value` (typed `ty`) at output slot
    // `o`: a carrier as its bits, a `Ref2` kind into scratch entry
    // `k` with its pair republished (axiom S3).
    let write_elem = |e: SlotElem,
                      ty: &Type,
                      k: usize,
                      o: usize,
                      value: TokenStream2|
     -> TokenStream2 {
        let kk = syn::Index::from(k);
        let publish = publish(k, o);
        match e {
            SlotElem::Jit(jt) => jt.write_to_u64_buffer_at(o, value),
            SlotElem::Maybe(jt) => {
                let write = jt.write_to_u64_buffer_at(o, quote!(__member));
                quote! {
                    match #value {
                        Some(__member) => { #write }
                        None => panic!(
                            "{} answered None on one of its outputs, and a compiled slot \
                             cannot carry a `None` for one output alone: run this program \
                             on an engine that keeps `None` (docs/design/engines.md §3.3)",
                            #func_name_str,
                        ),
                    }
                }
            }
            SlotElem::Vec(elem) => {
                let se = syn::Ident::new(elem, proc_macro2::Span::call_site());
                quote! {
                    {
                        let polydat::ast::ScratchBuf::#se(__buf) = &mut scratch[#kk] else {
                            unreachable!("scratch element type mismatch");
                        };
                        *__buf = #value;
                    }
                    #publish
                }
            }
            SlotElem::Str => quote! {
                scratch[#kk].set_str(::core::convert::AsRef::<str>::as_ref(&#value));
                #publish
            },
            SlotElem::Bytes => quote! {
                scratch[#kk].set_bytes(::core::convert::AsRef::<[u8]>::as_ref(&#value));
                #publish
            },
            SlotElem::Json => quote! {
                scratch[#kk].set_value(polydat::ast::Value::Json(#value));
                #publish
            },
            SlotElem::VecShared(elem) => {
                let se = syn::Ident::new(elem, proc_macro2::Span::call_site());
                quote! {
                    {
                        let polydat::ast::ScratchBuf::#se(__buf) = &mut scratch[#kk] else {
                            unreachable!("scratch element type mismatch");
                        };
                        __buf.clear();
                        __buf.extend_from_slice((#value).as_slice());
                    }
                    #publish
                }
            }
            SlotElem::Ext => quote! {
                scratch[#kk].set_value(<#ty as polydat::derive_support::Wire>::inject(#value));
                #publish
            },
            SlotElem::HandleArc => quote! {
                scratch[#kk].set_value(polydat::ast::Value::handle(#value));
                #publish
            },
            SlotElem::HandleWire => quote! {
                scratch[#kk].set_ref_value(<#ty as polydat::derive_support::Wire>::inject(#value));
                #publish
            },
        }
    };
    // The write of `result` (typed `ret_ty`) by shape.
    let write_for = |shape: &SlotRet| -> TokenStream2 {
        match shape {
            SlotRet::Elem(e) => write_elem(*e, &ret_ty, 0, 0, quote!(result)),
            SlotRet::Poly => quote! {
                polydat::derive_support::write_poly(__out_type, result, scratch, outputs);
            },
            SlotRet::Tuple(elems) => {
                let types = tuple_ret_elems
                    .as_ref()
                    .expect("a tuple shape comes from a tuple return");
                let locals: Vec<Ident> = (0..elems.len())
                    .map(|i| format_ident!("__r_{}", i))
                    .collect();
                let mut k = 0usize;
                let mut o = 0usize;
                let writes: Vec<TokenStream2> = elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        let local = &locals[i];
                        let w = write_elem(*e, &types[i], k, o, quote!(#local));
                        if e.is_ref() {
                            k += 1;
                        }
                        o += e.width();
                        w
                    })
                    .collect();
                quote! {
                    let ( #( #locals ),* ) = result;
                    #( #writes )*
                }
            }
        }
    };
    // A `HandleWire` element is admitted by its `Wire` port, which is a
    // constant of the type the macro cannot read: the kit checks it
    // when it is built and declines a port whose value does not ride
    // whole in a scratch entry, as a handle and the dataset values do
    // (`derive_support::rides_whole`).
    let handle_port_check = |ty: &Type| -> TokenStream2 {
        quote! {
            if !polydat::derive_support::rides_whole(
                <#ty as polydat::derive_support::Wire>::PORT,
            ) {
                return None;
            }
        }
    };
    let ret_port_checks = |shape: &SlotRet| -> TokenStream2 {
        match shape {
            SlotRet::Elem(SlotElem::HandleWire) => handle_port_check(&ret_ty),
            SlotRet::Tuple(elems) => {
                let types = tuple_ret_elems
                    .as_ref()
                    .expect("a tuple shape comes from a tuple return");
                let checks: Vec<TokenStream2> = elems
                    .iter()
                    .zip(types.iter())
                    .filter(|(e, _)| matches!(e, SlotElem::HandleWire))
                    .map(|(_, t)| handle_port_check(t))
                    .collect();
                quote!( #( #checks )* )
            }
            _ => quote!(),
        }
    };
    // The scratch entries a return shape owns, in port order.
    let scratch_for = |shape: &SlotRet| -> TokenStream2 {
        match shape {
            SlotRet::Elem(e) => {
                let elems: Vec<TokenStream2> = e.scratch_elem().into_iter().collect();
                quote!(vec![ #( #elems ),* ])
            }
            SlotRet::Poly => quote!(
                polydat::ast::SlotShape::scratch_elem(&__out_type)
                    .into_iter()
                    .collect::<Vec<_>>()
            ),
            SlotRet::Tuple(elems) => {
                let elems: Vec<TokenStream2> =
                    elems.iter().filter_map(|e| e.scratch_elem()).collect();
                quote!(vec![ #( #elems ),* ])
            }
        }
    };
    // A polymorphic return encodes by the node's resolved output type,
    // which for the split-halves shape is the type of the first value
    // wire, the graph's own slot for the output being a placeholder
    // there. The graph colored the output slot by the declared port,
    // so a resolved type of another color has no slot to land in and
    // the node stays interpreted.
    let out_type_for = |shape: &SlotRet, fixed_ports: usize| -> TokenStream2 {
        if !matches!(shape, SlotRet::Poly) {
            return quote!();
        }
        let fixed = syn::Index::from(fixed_ports);
        let resolve = if is_split_halves {
            quote!(*wire_types.get(#fixed + (wire_types.len() - #fixed) / 2)?)
        } else {
            quote!(self.meta().outs[0].typ)
        };
        quote! {
            let __out_type: polydat::ast::PortType = #resolve;
            if polydat::ast::SlotShape::slot_color(&__out_type) != polydat::ast::SlotShape::slot_color(&self.meta().outs[0].typ) {
                return None;
            }
        }
    };
    let elem_ty_tokens = |elem: &str| -> TokenStream2 {
        match elem {
            "F32" => quote!(f32),
            "F64" => quote!(f64),
            "F16" => quote!(polydat::half::f16),
            "I8" => quote!(i8),
            "I16" => quote!(i16),
            "I32" => quote!(i32),
            "I64" => quote!(i64),
            "U64" => quote!(u64),
            "Bool" => quote!(bool),
            "VecStr" => quote!(::std::sync::Arc<str>),
            _ => unreachable!(),
        }
    };

    let compiled_members_impl: TokenStream2 = match &attrs.compiled_members {
        Some(path) => quote! {
            fn compiled_slot_members(&self, wire_types: &[polydat::ast::PortType], engine: polydat::Engine) -> Option<polydat::ast::CompiledMembersKit> {
                Some(#path(self, wire_types, engine))
            }
        },
        None => quote!(),
    };
    let compiled_slot_impl: TokenStream2 = if let Some(path) = &attrs.compiled_slot_override {
        quote! {
            fn compiled_slot(&self, wire_types: &[polydat::ast::PortType], engine: polydat::Engine) -> Option<polydat::ast::CompiledSlotKit> {
                Some(#path(self, wire_types, engine))
            }
        }
    } else if let Some((shapes, ret_shape)) = &slot_plan {
        // Captures: consts and const lists by clone, then setups
        // recomputed from those captured consts exactly as `new()`
        // computes them (a setup is a pure function of its consts).
        let mut captures: Vec<TokenStream2> = Vec::new();
        for (a, shape) in args.iter().zip(shapes.iter()) {
            let n = &a.name;
            match shape {
                SlotArg::Const(_) | SlotArg::ConstVec(_) | SlotArg::SetupStatic => {
                    captures.push(quote!(let #n = self.#n.clone();))
                }
                // A `DeclaredValue` reads with the port type the node
                // holds for it, as `eval` does.
                SlotArg::Poly if a.reads_declared => {
                    let field = declared_type_field(a);
                    let local = format_ident!("__{}_declared", a.name);
                    captures.push(quote!(let #local: polydat::ast::PortType = self.#field;))
                }
                _ => {}
            }
        }
        for (a, shape) in args.iter().zip(shapes.iter()) {
            if let (SlotArg::Setup, ArgKind::Setup(spec)) = (shape, &a.kind) {
                let n = &a.name;
                let setup_fn = &spec.setup_fn;
                let src_exprs: Vec<TokenStream2> = spec
                    .source_args
                    .iter()
                    .map(|src| match const_shape_by_name.get(&src.to_string()) {
                        Some(ConstSourceShape::ScalarStr) => quote!(#src.as_str()),
                        Some(ConstSourceShape::ScalarValue) => quote!(#src),
                        Some(ConstSourceShape::ScalarRef) => quote!(&#src),
                        Some(ConstSourceShape::VecValues) => quote!(&#src),
                        None => quote!(#src),
                    })
                    .collect();
                captures.push(quote!(let #n = #setup_fn( #( #src_exprs ),* );));
            }
        }
        // The reads walk the input slots with two run-time counters:
        // `__i`, the slot the next read starts at, and `__p`, its port,
        // which indexes the wire types the kernel handed the kit. A
        // polymorphic port and a variadic element are as wide as the
        // wire that feeds them, so their widths are read at run time.
        let fixed_ports: usize = shapes
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SlotArg::Jit(_)
                        | SlotArg::Option(_)
                        | SlotArg::Config(_)
                        | SlotArg::Vec(_)
                        | SlotArg::Str { .. }
                        | SlotArg::Bytes { .. }
                        | SlotArg::JsonRef
                        | SlotArg::JsonArc
                        | SlotArg::Ext
                        | SlotArg::HandleArc(_)
                        | SlotArg::HandleWire
                        | SlotArg::Poly
                )
            })
            .count();
        let fixed = syn::Index::from(fixed_ports);
        // SAFETY (emitted): the pair was published by the producing
        // step into storage with a proven owner (its own scratch, an
        // extern's stored value, an interned constant, or a boundary
        // value alive for the call), and the layer-3 ownership rule
        // keeps it alive until that producer reruns.
        let pair_slice = |elem: TokenStream2| -> TokenStream2 {
            quote!(unsafe {
                ::core::slice::from_raw_parts(
                    inputs[__i] as usize as *const #elem,
                    inputs[__i + 1] as usize,
                )
            })
        };
        let str_read = {
            let s = pair_slice(quote!(u8));
            quote!(unsafe { ::core::str::from_utf8_unchecked(#s) })
        };
        let bytes_read = pair_slice(quote!(u8));
        let arg_reads: Vec<TokenStream2> = args
            .iter()
            .zip(shapes.iter())
            .map(|(a, shape)| {
                let n = &a.name;
                let ty = &a.declared_ty;
                match shape {
                    SlotArg::Jit(jt) => {
                        let read = jt.read_from_u64_buffer(0);
                        let w = jt.width();
                        quote! {
                            let #n = { let inputs = &inputs[__i..]; #read };
                            __i += #w;
                            __p += 1;
                        }
                    }
                    SlotArg::Option(jt) => {
                        let read = jt.read_from_u64_buffer(0);
                        quote! {
                            let #n: #ty = Some({ let inputs = &inputs[__i..]; #read });
                            __i += 1;
                            __p += 1;
                        }
                    }
                    SlotArg::Config(ConfigInner::Jit(jt)) => {
                        let read = jt.read_from_u64_buffer(0);
                        let w = jt.width();
                        quote! {
                            let #n: #ty = polydat::derive_support::Config({ let inputs = &inputs[__i..]; #read });
                            __i += #w;
                            __p += 1;
                        }
                    }
                    SlotArg::Config(ConfigInner::Str) => quote! {
                        let __s: &str = #str_read;
                        let #n: #ty = polydat::derive_support::Config(::core::convert::From::from(__s));
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::Config(ConfigInner::Bytes) => quote! {
                        let __b: &[u8] = #bytes_read;
                        let #n: #ty = polydat::derive_support::Config(::core::convert::From::from(__b));
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::Vec(elem) => {
                        let et = elem_ty_tokens(elem);
                        let s = pair_slice(et.clone());
                        quote! {
                            let #n: &[#et] = #s;
                            __i += 2;
                            __p += 1;
                        }
                    }
                    SlotArg::Str { owned } => {
                        let bind = if *owned {
                            quote!(let #n: #ty = ::core::convert::From::from(__s);)
                        } else {
                            quote!(let #n: &str = __s;)
                        };
                        quote! {
                            let __s: &str = #str_read;
                            #bind
                            __i += 2;
                            __p += 1;
                        }
                    }
                    SlotArg::Bytes { owned } => {
                        let bind = if *owned {
                            quote!(let #n: #ty = ::core::convert::From::from(__b);)
                        } else {
                            quote!(let #n: &[u8] = __b;)
                        };
                        quote! {
                            let __b: &[u8] = #bytes_read;
                            #bind
                            __i += 2;
                            __p += 1;
                        }
                    }
                    SlotArg::JsonRef => quote! {
                        let #n = match polydat::derive_support::ref_value(&inputs[__i..]) {
                            polydat::ast::Value::Json(__j) => &**__j,
                            __other => panic!("expected Json wire, got {__other:?}"),
                        };
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::JsonArc => quote! {
                        let #n = match polydat::derive_support::ref_value(&inputs[__i..]) {
                            polydat::ast::Value::Json(__j) => __j.clone(),
                            __other => panic!("expected Json wire, got {__other:?}"),
                        };
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::Ext | SlotArg::HandleWire => quote! {
                        let #n: #ty = <#ty as polydat::derive_support::Wire>::extract(
                            polydat::derive_support::ref_value(&inputs[__i..]),
                        );
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::HandleArc(inner) => quote! {
                        let #n: std::sync::Arc<#inner> =
                            match polydat::derive_support::ref_value(&inputs[__i..]) {
                                polydat::ast::Value::Handle(__h) => __h
                                    .clone()
                                    .downcast::<#inner>()
                                    .expect("Handle type mismatch — wiring bug"),
                                __other => panic!("expected Handle, got {__other:?}"),
                            };
                        __i += 2;
                        __p += 1;
                    },
                    SlotArg::Poly if a.reads_declared => {
                        let local = format_ident!("__{}_declared", a.name);
                        quote! {
                            let #n = polydat::derive_support::DeclaredValue::new(
                                polydat::derive_support::read_poly(__wire_types[__p], &inputs[__i..]),
                                #local,
                            );
                            __i += polydat::ast::SlotShape::slot_width(&__wire_types[__p]);
                            __p += 1;
                        }
                    }
                    SlotArg::Poly => quote! {
                        let #n: polydat::ast::Value =
                            polydat::derive_support::read_poly(__wire_types[__p], &inputs[__i..]);
                        __i += polydat::ast::SlotShape::slot_width(&__wire_types[__p]);
                        __p += 1;
                    },
                    SlotArg::Variadic(elem) => {
                        // A variadic takes every remaining port, or in
                        // the split-halves shape (`pick`), its half of
                        // them: the selectors first, then the values.
                        let count = if is_split_halves {
                            let pos = variadic_positions[&a.name.to_string()];
                            if pos == 0 {
                                quote!((__wire_types.len() - #fixed) / 2)
                            } else {
                                quote!(__wire_types.len() - #fixed - (__wire_types.len() - #fixed) / 2)
                            }
                        } else {
                            quote!(__wire_types.len() - #fixed)
                        };
                        let owned = format_ident!("__{}_owned", a.name);
                        let view = elem.body_view(quote!(&#owned[..]));
                        let (elem_ty, extract, width) = match elem {
                            VariadicElement::U64 => (quote!(u64), quote!(inputs[__i]), quote!(1)),
                            VariadicElement::Bool => (quote!(bool), quote!(inputs[__i] != 0), quote!(1)),
                            VariadicElement::I64 => (quote!(i64), quote!(inputs[__i] as i64), quote!(1)),
                            VariadicElement::F64 => {
                                (quote!(f64), quote!(f64::from_bits(inputs[__i])), quote!(1))
                            }
                            VariadicElement::BorrowedStr => (quote!(&str), str_read.clone(), quote!(2)),
                            VariadicElement::OwnedString => {
                                (quote!(String), quote!((#str_read).to_string()), quote!(2))
                            }
                            VariadicElement::Value => (
                                quote!(polydat::ast::Value),
                                quote!(polydat::derive_support::read_poly(__wire_types[__p], &inputs[__i..])),
                                quote!(polydat::ast::SlotShape::slot_width(&__wire_types[__p])),
                            ),
                            VariadicElement::DeclaredValue => (
                                quote!(polydat::derive_support::DeclaredValue),
                                quote!(polydat::derive_support::DeclaredValue::new(
                                    polydat::derive_support::read_poly(__wire_types[__p], &inputs[__i..]),
                                    __wire_types[__p],
                                )),
                                quote!(polydat::ast::SlotShape::slot_width(&__wire_types[__p])),
                            ),
                        };
                        // A run of whole words is read in place: the
                        // kit allocates nothing per call.
                        let count_local = format_ident!("__{}_count", a.name);
                        if let Some(in_place) =
                            elem.words_view(quote!(&inputs[__i..__i + #count_local]))
                        {
                            return quote! {
                                let #count_local: usize = #count;
                                let #n = #in_place;
                                __i += #count_local;
                                __p += #count_local;
                            };
                        }
                        quote! {
                            let mut #owned: Vec<#elem_ty> = Vec::with_capacity(#count);
                            for _ in 0..#count {
                                let __v: #elem_ty = #extract;
                                __i += #width;
                                __p += 1;
                                #owned.push(__v);
                            }
                            let #n = #view;
                        }
                    }
                    SlotArg::Const(shape) => {
                        let wrap = shape.wrap_as_const(quote!(#n));
                        quote!(let #n = #wrap;)
                    }
                    SlotArg::ConstVec(ListForm::Borrowed) => {
                        quote!(let #n = polydat::derive_support::Const(&#n[..]);)
                    }
                    SlotArg::ConstVec(ListForm::Owned) => {
                        quote!(let #n = polydat::derive_support::Const(#n.clone());)
                    }
                    SlotArg::Setup | SlotArg::SetupStatic => quote!(let #n = &#n;),
                }
            })
            .collect();
        let arg_names: Vec<&syn::Ident> = args.iter().map(|a| &a.name).collect();
        let write = write_for(ret_shape);
        let scratch = scratch_for(ret_shape);
        let out_type = out_type_for(ret_shape, fixed_ports);
        let arg_port_checks: Vec<TokenStream2> = args
            .iter()
            .zip(shapes.iter())
            .filter(|(_, s)| matches!(s, SlotArg::HandleWire))
            .map(|(a, _)| handle_port_check(&a.declared_ty))
            .collect();
        let ret_checks = ret_port_checks(ret_shape);
        // A body that may answer `None` gets a closure that says so: it
        // writes the value and returns `true`, or writes nothing and
        // returns `false` (`SlotOp::MayAnswerNone`).
        let kit = if answers_none && member_answers_none {
            // `None` on every output, or on one member alone: the
            // closure says neither (see `member_answers_none`).
            quote! {
                polydat::ast::CompiledSlotKit::new(__scratch, move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [polydat::ast::ScratchBuf]| {
                    let mut __i: usize = 0;
                    let mut __p: usize = 0;
                    #( #arg_reads )*
                    match Self::__polydat_body_opt( #( #arg_names ),* ) {
                        Some(result) => { #write }
                        None => panic!(
                            "{} answered None on its outputs, and this compiled slot does \
                             not carry a `None`: run this program on an engine that keeps \
                             `None` (docs/design/engines.md §3.3)",
                            #func_name_str,
                        ),
                    }
                })
            }
        } else if answers_none {
            quote! {
                polydat::ast::CompiledSlotKit::may_answer_none(__scratch, move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [polydat::ast::ScratchBuf]| -> bool {
                    let mut __i: usize = 0;
                    let mut __p: usize = 0;
                    #( #arg_reads )*
                    match Self::__polydat_body_opt( #( #arg_names ),* ) {
                        Some(result) => {
                            #write
                            true
                        }
                        None => false,
                    }
                })
            }
        } else {
            quote! {
                polydat::ast::CompiledSlotKit::new(__scratch, move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [polydat::ast::ScratchBuf]| {
                    let mut __i: usize = 0;
                    let mut __p: usize = 0;
                    #( #arg_reads )*
                    let result: #ret_ty = Self::__polydat_body( #( #arg_names ),* );
                    #write
                })
            }
        };
        quote! {
            #[allow(unused_mut, unused_variables, unused_assignments, clippy::unused_unit)]
            fn compiled_slot(&self, wire_types: &[polydat::ast::PortType], _engine: polydat::Engine) -> Option<polydat::ast::CompiledSlotKit> {
                #( #arg_port_checks )*
                #ret_checks
                #( #captures )*
                #out_type
                let __wire_types: Vec<polydat::ast::PortType> = wire_types.to_vec();
                let __scratch: Vec<polydat::ast::ScratchElem> = #scratch;
                Some(#kit)
            }
        }
    } else if let Some(shape) = fallible_ret.as_ref().filter(|s| s.has_ref()) {
        // A fallible node whose cached value is a `Ref2` kind: the
        // closure writes the same value into its scratch every run it
        // is asked for, which is once, since nothing reaches it.
        let write = write_for(shape);
        let scratch = scratch_for(shape);
        let out_type = out_type_for(shape, 0);
        let ret_checks = ret_port_checks(shape);
        quote! {
            #[allow(unused_variables)]
            fn compiled_slot(&self, wire_types: &[polydat::ast::PortType], _engine: polydat::Engine) -> Option<polydat::ast::CompiledSlotKit> {
                #ret_checks
                #out_type
                let __cached = self.__polydat_cached.clone();
                Some(polydat::ast::CompiledSlotKit::new(#scratch, move |_inputs: &[u64], outputs: &mut [u64], scratch: &mut [polydat::ast::ScratchBuf]| {
                    let result: #ret_ty = __cached.clone();
                    #write
                }))
            }
        }
    } else {
        quote!()
    };

    let emit_jit_constants = attrs.jit_constants_override.is_some() || jit_eligible;

    // Body sharing: extract the function body into a private
    // associated fn `__polydat_body` when JIT is emitted. Both
    // `eval()` (Value boxing path) and `compiled_u64()` (u64
    // buffer path) call it. Single source of truth.
    //
    // When JIT is not emitted, the body stays inlined inside
    // `eval()`'s current `#[allow(unused_variables)]` block
    // (Setup-bearing nodes need this — their body references
    // setup-derived locals via `let n = &self.n` bindings).

    let use_shared_body = jit_eligible || slot_eligible;

    // Body-fn parameter list — every arg in its DECLARED form
    // (wire as bare type, const as `Const<T>`, setup as `&T`).
    let body_params: Vec<TokenStream2> = args
        .iter()
        .map(|a| {
            let n = &a.name;
            let t = &a.declared_ty;
            // A `Const<T>` is spelled by its bare name in the source
            // signature; the shared body must not depend on the
            // module having imported it.
            if let (ArgKind::Const(_) | ArgKind::ConstVec(..), syn::Type::Path(p)) = (&a.kind, t)
                && let Some(last) = p.path.segments.last()
                && last.ident == "Const"
            {
                let generics = &last.arguments;
                return quote!(#n: polydat::derive_support::Const #generics);
            }
            quote!(#n: #t)
        })
        .collect();

    // The lint allowances the function itself declares hold for the
    // body it is written as (`#[allow(clippy::too_many_arguments)]` on a
    // node with many parameters).
    let body_allows: Vec<&syn::Attribute> = func
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("allow"))
        .collect();
    let body_fn_def: TokenStream2 = if is_fallible {
        // Fallible body. Body returns the
        // declared Result<T, E>; try_new runs it once at
        // construction and propagates Err as String via Into.
        quote! {
            #[inline(always)]
            #[allow(unused_variables)]
            #[allow(clippy::ptr_arg)]
            #( #body_allows )*
            fn __polydat_body( #( #body_params ),* ) -> #declared_ret_ty #block
        }
    } else if use_shared_body && answers_none {
        // The body as written, which may answer `None`: `eval` writes
        // it as `Value::None`, and the slot kit's closure, which is
        // the only compiled form such a node has, returns `false` for
        // it (`SlotOp::MayAnswerNone`).
        quote! {
            #[inline(always)]
            #[allow(unused_variables)]
            #[allow(clippy::ptr_arg)]
            #( #body_allows )*
            fn __polydat_body_opt( #( #body_params ),* ) -> Option<#ret_ty> #block
        }
    } else if use_shared_body {
        quote! {
            #[inline(always)]
            #[allow(unused_variables)]
            #[allow(clippy::ptr_arg)]
            #( #body_allows )*
            fn __polydat_body( #( #body_params ),* ) -> #ret_ty #block
        }
    } else {
        quote!()
    };

    // Helper: emit `outputs[idx] = <conversion>(value)` for a
    // given element type. Owned types route
    // through `<T as Wire>::inject`; Handle keeps its inline
    // upcast (no blanket impl works). Returning a borrow shape
    // (`&str`, `&[u8]`, etc.) from a node body is unusual but
    // supported: the borrow's `into()` already exists for the
    // canonical `Value` constructor; we emit that directly.
    let output_assign = |idx_lit: TokenStream2,
                         elem_ty: &Type,
                         local: TokenStream2|
     -> TokenStream2 {
        if classify_wrapper_wire(elem_ty) == Some(WrapperWire::Handle) {
            quote! {
                outputs[#idx_lit] = polydat::ast::Value::handle(#local);
            }
        } else if classify_polywire(elem_ty) {
            // PolyWire return: body returns `Value` directly, move
            // it into the outputs slot. No trait dispatch — Value
            // has no static port type (it's polymorphic at runtime).
            quote! {
                outputs[#idx_lit] = #local;
            }
        } else if let Some(borrow) = is_borrow_wire_shape(elem_ty) {
            // Borrow-typed returns: construct the matching Value
            // variant from the borrow via the existing
            // `Into<Value>` / Arc::from path. `&str` →
            // `Value::Str(arc)`; `&[u8]` → `Value::Bytes(arc)`;
            // typed-vec borrows → `Value::Vec*(SliceArc::from(slice))`.
            match borrow {
                BorrowWire::Str => quote! {
                    outputs[#idx_lit] = polydat::ast::Value::Str((#local).into());
                },
                BorrowWire::Bytes => quote! {
                    outputs[#idx_lit] = polydat::ast::Value::Bytes((#local).into());
                },
                BorrowWire::Json => quote! {
                    outputs[#idx_lit] = polydat::ast::Value::Json(::std::sync::Arc::new((#local).clone()));
                },
                BorrowWire::Vec(variant, _) => {
                    let v = syn::Ident::new(variant, proc_macro2::Span::call_site());
                    quote! {
                        outputs[#idx_lit] = polydat::ast::Value::#v(polydat::ast::SliceArc::from_vec((#local).to_vec()));
                    }
                }
            }
        } else {
            quote! {
                outputs[#idx_lit] = <#elem_ty as polydat::derive_support::Wire>::inject(#local);
            }
        }
    };

    // `DynamicOutputs<T>` — build the `outs:` vec at
    // construction from the driving `Const<Vec<C>>` arg's
    // length. Used by both the infallible `new()` and the
    // fallible `try_new()` paths below.
    let outs_build: TokenStream2 = if let (Some(inner), Some(count_arg)) =
        (&dynamic_outputs_inner, &dynamic_outputs_count_arg)
    {
        quote! {
            let outs: Vec<polydat::ast::Port> = (0..#count_arg.len())
                .map(|__i| polydat::ast::Port::new(
                    format!("d{}", __i),
                    <#inner as polydat::derive_support::Wire>::PORT,
                ))
                .collect();
        }
    } else {
        quote! {
            let outs = vec![ #(
                polydat::ast::Port::new(#output_names_strs, #output_port_types)
            ),* ];
        }
    };

    // Result → outputs translation. For
    // single-output, write `outputs[0] = ...(result)`. For
    // tuple-output, destructure and per-element write. For
    // `DynamicOutputs<T>`, iterate the returned Vec
    // and inject each element via the inner type's Wire impl.
    let result_to_outputs: TokenStream2 = if let Some(inner) = &dynamic_outputs_inner {
        let inject_one = if classify_polywire(inner) {
            quote!(__elem)
        } else if let Some(borrow) = is_borrow_wire_shape(inner) {
            match borrow {
                BorrowWire::Str => quote!(polydat::ast::Value::Str((__elem).into())),
                BorrowWire::Bytes => quote!(polydat::ast::Value::Bytes((__elem).into())),
                BorrowWire::Json => quote!(polydat::ast::Value::Json(::std::sync::Arc::new(
                    (__elem).clone()
                ))),
                BorrowWire::Vec(variant, _) => {
                    let v = syn::Ident::new(variant, proc_macro2::Span::call_site());
                    quote!(polydat::ast::Value::#v(polydat::ast::SliceArc::from_vec((__elem).to_vec())))
                }
            }
        } else {
            quote!(<#inner as polydat::derive_support::Wire>::inject(__elem))
        };
        quote! {
            for (__i, __elem) in result.0.into_iter().enumerate() {
                outputs[__i] = #inject_one;
            }
        }
    } else if let Some(elems) = &tuple_ret_elems {
        let locals: Vec<Ident> = (0..elems.len())
            .map(|i| format_ident!("__r_{}", i))
            .collect();
        let writes: Vec<TokenStream2> = elems
            .iter()
            .enumerate()
            .map(|(i, elem_ty)| {
                let local = &locals[i];
                let idx = syn::Index::from(i);
                output_assign(quote!(#idx), elem_ty, quote!(#local))
            })
            .collect();
        quote! {
            let ( #( #locals ),* ) = result;
            #( #writes )*
        }
    } else {
        output_assign(quote!(0), &ret_ty, quote!(result))
    };

    // Eval-path arg bindings + body-call. When JIT is emitted,
    // eval() unboxes from Values and calls `__polydat_body`.
    // When JIT is not emitted, the body stays inline in
    // `eval()` for back-compat with Setup-bearing nodes.
    let eval_body: TokenStream2 = if answers_none {
        // `None` is the answer on every output; a value is written as
        // any other node writes it.
        let call = if use_shared_body {
            let arg_names: Vec<&syn::Ident> = args.iter().map(|a| &a.name).collect();
            quote!(Self::__polydat_body_opt( #( #arg_names ),* ))
        } else {
            quote!((|| #block)())
        };
        quote! {
            #[allow(unused_variables)]
            {
                #( #arg_bindings )*
                let answer: Option<#ret_ty> = #call;
                match answer {
                    Some(result) => { #result_to_outputs }
                    None => {
                        for o in outputs.iter_mut() {
                            *o = polydat::ast::Value::None;
                        }
                    }
                }
            }
        }
    } else if use_shared_body {
        let arg_names: Vec<&syn::Ident> = args.iter().map(|a| &a.name).collect();
        quote! {
            #[allow(unused_variables)]
            {
                #( #arg_bindings )*
                let result: #ret_ty = Self::__polydat_body( #( #arg_names ),* );
                #result_to_outputs
            }
        }
    } else {
        quote! {
            #[allow(unused_variables)]
            {
                #( #arg_bindings )*
                let result: #ret_ty = (|| #block)();
                #result_to_outputs
            }
        }
    };

    // compiled_u64() emission. Three cases:
    //   (a) Override path supplied → call it.
    //   (b) JIT eligible and not opted out → emit closure that
    //       reads from u64 buffer, captures const fields by
    //       Copy, calls __polydat_body, writes back.
    //   (c) Otherwise → don't override the trait default
    //       (returns None).
    let state_impl: TokenStream2 = if let Some(path) = &attrs.state {
        quote! {
            fn scratch_layout(&self) -> Vec<polydat::ast::ScratchElem> {
                #path::layout(self)
            }
            fn eval_in(
                &self,
                scratch: &mut [polydat::ast::ScratchBuf],
                inputs: &[polydat::ast::Value],
                outputs: &mut [polydat::ast::Value],
            ) {
                #path::eval(self, scratch, inputs, outputs)
            }
        }
    } else {
        quote!()
    };

    let compiled_u64_impl: TokenStream2 = if let Some(path) = &attrs.compiled_u64_override {
        // Pass `&self` to the override fn so setup-derived state
        // (round_keys, half_bits, etc.) is reachable. The override
        // fn signature is `fn(&Self) -> CompiledU64Op`.
        quote! {
            fn compiled_u64(&self) -> Option<polydat::ast::CompiledU64Op> {
                Some(#path(self))
            }
        }
    } else if let Some(shape) = fallible_ret.as_ref().filter(|s| !s.has_ref()) {
        // A fallible node whose cached value is a carrier (or a tuple
        // of carriers): the closure writes it every run.
        let write = write_for(shape);
        quote! {
            fn compiled_u64(&self) -> Option<polydat::ast::CompiledU64Op> {
                let __cached = self.__polydat_cached.clone();
                Some(Box::new(move |_inputs: &[u64], outputs: &mut [u64]| {
                    let result: #ret_ty = __cached.clone();
                    #write
                }))
            }
        }
    } else if jit_eligible || u64_maybe_eligible {
        // Per-arg jit handling. Wire args read from inputs at
        // the next sequential index. Const args capture by Copy
        // from self at closure-creation time, then re-wrap as
        // `Const<T>` inside the closure for handoff to body.
        let jit_types = arg_jit_types.as_ref().unwrap();
        let mut wire_buf_idx = 0usize;

        let captures: Vec<TokenStream2> = args
            .iter()
            .filter_map(|a| match &a.kind {
                ArgKind::Wire | ArgKind::Variadic(_) => None,
                ArgKind::Const(_) => {
                    let n = &a.name;
                    Some(quote!(let #n = self.#n.clone();))
                }
                ArgKind::Setup(_) | ArgKind::PolyWire | ArgKind::ConstVec(..) => {
                    unreachable!("setup/polywire/constvec excludes JIT eligibility")
                }
            })
            .collect();

        let arg_reads: Vec<TokenStream2> = args
            .iter()
            .zip(jit_types.iter())
            .map(|(a, jt)| {
                let n = &a.name;
                let _ = jt;
                match &a.kind {
                    ArgKind::Wire => {
                        let read = jt.read_from_u64_buffer(wire_buf_idx);
                        wire_buf_idx += jt.width();
                        quote!(let #n = #read;)
                    }
                    ArgKind::Const(shape) => {
                        if *shape == ConstShape::Str {
                            quote!(let #n = polydat::derive_support::Const(#n.as_str());)
                        } else {
                            quote!(let #n = polydat::derive_support::Const(#n);)
                        }
                    }
                    ArgKind::Variadic(elem) => {
                        // A variadic of whole words: the rest of
                        // `inputs: &[u64]`, read in place as the
                        // element. Zero allocation, zero conversion.
                        // (Other variadics aren't JIT-eligible.)
                        let words = if wire_buf_idx == 0 {
                            quote!(inputs)
                        } else {
                            quote!(&inputs[#wire_buf_idx..])
                        };
                        let view = elem
                            .words_view(words)
                            .expect("only a variadic of whole words is JIT-eligible");
                        quote!(let #n = #view;)
                    }
                    ArgKind::Setup(_) | ArgKind::PolyWire | ArgKind::ConstVec(..) => unreachable!(),
                }
            })
            .collect();

        let arg_names: Vec<&syn::Ident> = args.iter().map(|a| &a.name).collect();
        // Multi-output write. For single-output
        // ret, `write` emits `outputs[0] = bits(result)`. For
        // tuple-output, destructure into locals and emit a
        // per-element write line.
        let write = if let Some(tuple_jits) = &tuple_ret_jit_types {
            let locals: Vec<Ident> = (0..tuple_jits.len())
                .map(|i| format_ident!("__jit_r_{}", i))
                .collect();
            // Per-element write at the element's slot OFFSET (the
            // prefix sum of preceding element widths — §8.4 L1).
            let mut out_off = 0usize;
            let writes: Vec<TokenStream2> = tuple_jits
                .iter()
                .enumerate()
                .map(|(i, jt)| {
                    let local = &locals[i];
                    let w = jt.write_to_u64_buffer_at(out_off, quote!(#local));
                    out_off += jt.width();
                    w
                })
                .collect();
            quote! {
                let ( #( #locals ),* ) = result;
                #( #writes )*
            }
        } else {
            let ret_jit = ret_jit_type.unwrap();
            ret_jit.write_to_u64_buffer(quote!(result))
        };

        if u64_maybe_eligible {
            // Writes the answer and returns `true`, or writes nothing
            // and returns `false` for `None`.
            quote! {
                fn compiled_u64_maybe(&self) -> Option<polydat::ast::CompiledU64MaybeOp> {
                    #( #captures )*
                    Some(Box::new(move |inputs: &[u64], outputs: &mut [u64]| -> bool {
                        #( #arg_reads )*
                        match Self::__polydat_body_opt( #( #arg_names ),* ) {
                            Some(result) => {
                                #write
                                true
                            }
                            None => false,
                        }
                    }))
                }
            }
        } else {
            quote! {
                fn compiled_u64(&self) -> Option<polydat::ast::CompiledU64Op> {
                    #( #captures )*
                    Some(Box::new(move |inputs: &[u64], outputs: &mut [u64]| {
                        #( #arg_reads )*
                        let result: #ret_ty = Self::__polydat_body( #( #arg_names ),* );
                        #write
                    }))
                }
            }
        }
    } else {
        quote!()
    };

    // jit_constants() emission. Three cases:
    //   (a) Override path supplied → call it with `&self`.
    //   (b) JIT eligible and not opted out → emit a Vec<u64>
    //       built from const fields in declaration order,
    //       bit-reinterpreting f64 and 0/1-encoding bool.
    //   (c) Otherwise → don't override the trait default.
    // `constant_inputs = <path>`: the node's rule over the wire inputs
    // the build knows.
    let constant_inputs_impl: TokenStream2 = match &attrs.constant_inputs {
        Some(path) => quote! {
            fn check_constant_inputs(
                &self,
                constant: &dyn Fn(usize) -> Option<polydat::ast::Value>,
            ) -> Result<(), polydat::ast::ConstantInputRefusal> {
                #path(self, constant)
            }
        },
        None => quote!(),
    };
    let jit_constants_impl: TokenStream2 = if let Some(path) = &attrs.jit_constants_override {
        quote! {
            fn jit_constants(&self) -> Vec<u64> {
                #path(self)
            }
        }
    } else if emit_jit_constants {
        let const_encodings: Vec<TokenStream2> = args
            .iter()
            .filter_map(|a| match &a.kind {
                ArgKind::Const(shape) => {
                    let jt = const_shape_to_jit_type(*shape)?;
                    let n = &a.name;
                    Some(jt.const_field_as_u64(quote!(self.#n)))
                }
                _ => None,
            })
            .collect();

        quote! {
            fn jit_constants(&self) -> Vec<u64> {
                vec![ #( #const_encodings ),* ]
            }
        }
    } else {
        quote!()
    };

    // purity() emission — only when attribute is set; otherwise
    // the trait default (`Pure`) is used.
    //
    // Two attribute shapes:
    //   - `Expr::Path` (e.g. `Nondeterministic`)
    //     → `Purity::Nondeterministic`
    //   - `Expr::Call` (e.g. `SideChannel(LogBuffer)`)
    //     → `Purity::SideChannel { sink: SideChannelSink::LogBuffer }`
    let purity_impl: TokenStream2 = match &attrs.purity {
        None => quote!(),
        Some(syn::Expr::Path(p)) => {
            let variant = &p.path;
            quote! {
                fn purity(&self) -> polydat::ast::Purity {
                    polydat::ast::Purity::#variant
                }
            }
        }
        Some(syn::Expr::Call(c)) => {
            // Dispatch on the variant head.
            //   SideChannel(<SideChannelSink variant>) →
            //     Purity::SideChannel { sink: SideChannelSink::<arg> }
            //   Nondeterministic(<&'static str reason>) →
            //     Purity::Nondeterministic { reason: <arg> }
            let syn::Expr::Path(head_path) = &*c.func else {
                return Err(syn::Error::new_spanned(
                    &c.func,
                    "purity call-form expects a Purity variant ident as the head.",
                ));
            };
            let head_ident = head_path.path.get_ident().ok_or_else(|| {
                syn::Error::new_spanned(
                    &c.func,
                    "purity call-form head must be a single Purity variant ident.",
                )
            })?;
            let arg = c.args.first().ok_or_else(|| {
                syn::Error::new_spanned(c, "purity call-form requires one argument.")
            })?;
            match head_ident.to_string().as_str() {
                "SideChannel" => quote! {
                    fn purity(&self) -> polydat::ast::Purity {
                        polydat::ast::Purity::SideChannel {
                            sink: polydat::ast::SideChannelSink::#arg,
                        }
                    }
                },
                "Nondeterministic" => quote! {
                    fn purity(&self) -> polydat::ast::Purity {
                        polydat::ast::Purity::Nondeterministic { reason: #arg }
                    }
                },
                other => {
                    return Err(syn::Error::new_spanned(
                        head_ident,
                        format!(
                            "purity call-form head `{other}` not recognized. \
                         Use `SideChannel(<sink>)` or `Nondeterministic(<reason>)`."
                        ),
                    ));
                }
            }
        }
        Some(other) => {
            return Err(syn::Error::new_spanned(
                other,
                "purity attribute must be a Purity variant path or call form",
            ));
        }
    };

    let simd_variant_impl: TokenStream2 = match &attrs.simd {
        None => quote!(),
        Some(vector_node) if attrs.simd_total => quote! {
            fn simd_variant(&self) -> Option<polydat::ast::SimdVariant> {
                Some(polydat::ast::SimdVariant::exact_total(#vector_node))
            }
        },
        Some(vector_node) => quote! {
            fn simd_variant(&self) -> Option<polydat::ast::SimdVariant> {
                Some(polydat::ast::SimdVariant::exact_fallible(#vector_node))
            }
        },
    };

    // Conditional FuncSig fields.
    let identity_field: TokenStream2 = if let Some(expr) = &attrs.identity {
        quote!(Some(#expr))
    } else {
        quote!(None)
    };

    // `variadic_ctor` only emitted for pure-variadic nodes (no
    // const args, no PolyWire). Const+variadic mixing would need
    // the ctor to thread the const values through, which it does
    // not do.
    let has_const_arg = args.iter().any(|a| matches!(a.kind, ArgKind::Const(_)));
    let has_polywire = args.iter().any(|a| matches!(a.kind, ArgKind::PolyWire));
    // A node whose output type is resolved from its wires cannot be
    // built from an arity alone, so it has no arity-only thunk; the
    // build closure, which has the wire types, is its one path. Nor
    // can a node whose setup reads the build context.
    let has_declared_list = args
        .iter()
        .any(|a| matches!(a.kind, ArgKind::Variadic(VariadicElement::DeclaredValue)));
    let variadic_ctor_field: TokenStream2 = if has_variadic
        && !has_const_arg
        && !has_polywire
        && !has_declared_list
        && !needs_variadic_out_type
        && !takes_ctx
    {
        // Split-halves: assembler passes TOTAL wire count; the
        // struct's `new()` takes per-half count, so divide by 2.
        if is_split_halves {
            quote!(Some(|n| Box::new(#struct_name::new(n / 2))))
        } else {
            quote!(Some(|n| Box::new(#struct_name::new(n))))
        }
    } else {
        quote!(None)
    };

    // An `Option<T>` arg auto-emits
    // `accepts_none_inputs() -> true`. The runtime kernel's
    // None propagation (engines.md §3.3) short-circuits `Value::None`
    // inputs by default; `Option<T>` is the canonical opt-in
    // shape that wants None routed to the body instead.
    // `Option<T>` wire args declare
    // None-tolerance via the type system; PolyWire (`Value`) args
    // ARE inherently None-tolerant (`Value::None` is just one of
    // the polymorphic variants). Both opt the node out of the
    // kernel's None short-circuit.
    // `propagates_none` withdraws the `Value` argument's declaration:
    // the kernel answers `None` for a `None` input without calling the
    // body (Rule 1), as for any typed argument.
    let has_none_aware_arg = attrs.accepts_none
        || args.iter().any(|a| match &a.kind {
            ArgKind::Wire => is_option_arg(&a.declared_ty),
            ArgKind::PolyWire => !attrs.propagates_none,
            _ => false,
        });
    let accepts_none_impl: TokenStream2 = if has_none_aware_arg {
        quote! {
            fn accepts_none_inputs(&self) -> bool { true }
        }
    } else {
        quote!()
    };
    // A body returning `Option<T>` may answer `None` for inputs that
    // all have a value, and so may one whose tuple has an `Option<T>`
    // member, which is `None` on that output alone.
    let answers_none_impl: TokenStream2 = if answers_none || member_answers_none {
        quote! {
            fn may_answer_none(&self) -> bool { true }
        }
    } else {
        quote!()
    };

    // `Const<Vec<C>>` implies
    // `Arity::VariadicConsts`. Mutually exclusive with the
    // wire-variadic case (the macro rejects mixing them earlier).
    let has_const_vec = args.iter().any(|a| matches!(a.kind, ArgKind::ConstVec(..)));
    let arity_field: TokenStream2 = if has_variadic {
        // Split-halves: `variadic_min` is interpreted
        // as PAIRS count; the FuncSig advertises 2× as total
        // wires so the assembler enforces the right floor.
        let min_wires = match (&attrs.variadic_min, is_split_halves) {
            (Some(v), true) => quote!(2 * (#v)),
            (Some(v), false) => quote!(#v),
            (None, _) => quote!(0),
        };
        quote!(polydat::dsl::registry::Arity::VariadicWires { min_wires: #min_wires })
    } else if has_const_vec {
        // min_consts = 0 by default; the workload-list shape
        // permits empty lists. Authors who want a minimum
        // declare it via `#[poly_default]` on the inner type or
        // by validating in the body.
        quote!(polydat::dsl::registry::Arity::VariadicConsts { min_consts: 0 })
    } else {
        quote!(polydat::dsl::registry::Arity::Fixed)
    };

    let commutativity_field: TokenStream2 = if let Some(c) = &attrs.commutativity {
        quote!(polydat::ast::Commutativity::#c)
    } else {
        quote!(polydat::ast::Commutativity::Positional)
    };

    // Fallible-mode emission. When the body
    // returns Result<T, E>, the macro:
    //   * adds a cached `__polydat_cached: T` struct field,
    //   * replaces `new(...)` with `try_new(...) -> Result<Self, String>`,
    //   * runs the body once inside try_new, captures Ok into the
    //     cache, propagates Err via Into<String>,
    //   * makes eval read the cached value (no per-eval body call).
    let ctor_doc = format!("A `{func_name_str}` node with the given constant arguments.");
    let (ctor_emission, eval_emission, build_call_emission): (
        TokenStream2,
        TokenStream2,
        TokenStream2,
    ) = if is_fallible {
        // body-arg pass list. In try_new() Const args arrive as
        // their `field_type_tokens()` form (String for Str, raw
        // primitive otherwise) and need wrapping as `Const<T>` for
        // the body's declared signature. Setup args are locals
        // produced by `setup_precomputes` — body takes `&local`.
        let body_arg_passes: Vec<TokenStream2> = args
            .iter()
            .map(|a| {
                let n = &a.name;
                match &a.kind {
                    ArgKind::Const(shape) => shape.wrap_as_const(quote!(#n)),
                    ArgKind::Setup(_) => quote!(&#n),
                    // Wire / PolyWire / Variadic are rejected
                    // earlier for fallible nodes — unreachable.
                    _ => quote!(#n),
                }
            })
            .collect();
        // Local wrapping: each Const arg comes in as the wrapper
        // (matching new_params), so we forward it directly. The
        // body receives `Const<T>` and unwraps via .0 or .as_str()
        // in its own code.
        let try_new = quote! {
            #[doc = #ctor_doc]
            pub fn try_new( #( #new_params ),* ) -> ::std::result::Result<Self, String> {
                #( #setup_precomputes )*
                let mut ins: Vec<polydat::ast::Slot> = vec![ #( #slot_exprs ),* ];
                #( #variadic_slot_extends )*
                #outs_build
                // Invoke the body once; propagate Err as String.
                let __polydat_cached = match Self::__polydat_body( #( #body_arg_passes ),* ) {
                    Ok(v) => v,
                    Err(e) => return Err(Into::<String>::into(e)),
                };
                Ok(Self {
                    meta: polydat::ast::NodeMeta {
                        name: #func_name_str.into(),
                        ins,
                        outs,
                    },
                    #( #new_field_inits, )*
                    __polydat_cached,
                })
            }
        };
        // eval reads the cached value; no body call.
        let out_assign = output_assign(quote!(0), &ret_ty, quote!(self.__polydat_cached.clone()));
        let ev = quote! {
            #[allow(unused_variables)]
            { #out_assign }
        };
        // build closure: call try_new and propagate Err.
        let bc = quote! {
            Some(match #struct_name::try_new( #( #new_call_args ),* ) {
                Ok(n) => Ok(Box::new(n) as Box<dyn polydat::ast::PolydatNode>),
                Err(e) => Err(e),
            })
        };
        (try_new, ev, bc)
    } else {
        let ctor = quote! {
            #[doc = #ctor_doc]
            pub fn new( #( #new_params ),* ) -> Self {
                // Setup pre-computes (FnOnce-
                // equivalent — emitted once by the macro,
                // never reachable by any other code path).
                #( #setup_precomputes )*
                // Build the `ins` slot list. Const args and
                // singleton wires already appear in `slot_exprs`;
                // variadic args append N slots per `n_wires`.
                let mut ins: Vec<polydat::ast::Slot> = vec![ #( #slot_exprs ),* ];
                #( #variadic_slot_extends )*
                #outs_build
                Self {
                    meta: polydat::ast::NodeMeta {
                        name: #func_name_str.into(),
                        ins,
                        outs,
                    },
                    #( #new_field_inits, )*
                }
            }
        };
        let ev = quote!(#eval_body);
        // Wrap `new()` in `catch_unwind` so that panics from
        // `#[poly_const]` setup functions (Regex parse failures,
        // file-not-found from filename consts, "value:weight"
        // parse failures, etc.) surface as build-closure `Err`
        // values rather than unwinding through the compile path.
        // The runtime sees `name` here as the DSL-registered
        // function name; the message is prefixed for traceability.
        let bc = quote! {
            Some(match ::std::panic::catch_unwind(
                ::std::panic::AssertUnwindSafe(|| #struct_name::new( #( #new_call_args ),* ))
            ) {
                Ok(node) => Ok(Box::new(node) as Box<dyn polydat::ast::PolydatNode>),
                Err(panic) => {
                    let msg = panic.downcast_ref::<&str>().copied()
                        .or_else(|| panic.downcast_ref::<String>().map(|s| s.as_str()))
                        .unwrap_or("<non-string panic>");
                    Err(format!("{}: construction failed: {}", #func_name_str, msg))
                }
            })
        };
        (ctor, ev, bc)
    };

    // Cached field for fallible mode. T = `ret_ty` (the Ok inner).
    let cached_field: TokenStream2 = if is_fallible {
        quote!(__polydat_cached: #ret_ty,)
    } else {
        quote!()
    };

    // The node's documentation: the function's own doc comments on the
    // struct the macro generates, or a line naming the node, and a line
    // for the constructor, so a generated node is documented as the
    // function that defines it is. The same text fills the registered
    // signature: the first paragraph is its `description`, the rest
    // its `help`.
    let fn_docs: Vec<&syn::Attribute> = func
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .collect();
    let struct_doc = if fn_docs.is_empty() {
        let text = format!("The `{func_name_str}` node.");
        quote! { #[doc = #text] }
    } else {
        quote! { #( #fn_docs )* }
    };
    let (description, help) = doc_text(&fn_docs);
    let description_lit = syn::LitStr::new(&description, proc_macro2::Span::call_site());
    let help_lit = syn::LitStr::new(&help, proc_macro2::Span::call_site());
    // The node's own validator, when it declared one.
    let validate_emission = match &attrs.validate_fn {
        Some(p) => quote!(Some(#p as polydat::dsl::const_constraints::NodeValidator)),
        None => quote!(None),
    };

    let result = quote! {
        #struct_doc
        pub struct #struct_name {
            meta: polydat::ast::NodeMeta,
            #( #struct_fields, )*
            #cached_field
        }

        #default_impl

        #fused_node_impl

        impl #struct_name {
            #ctor_emission

            // Shared `__polydat_body` extracted
            // when the node is JIT-eligible. Both `eval()` and
            // `compiled_u64()` call it. Empty token stream when
            // JIT is not emitted (body stays inlined in eval).
            #body_fn_def
        }

        impl polydat::ast::PolydatNode for #struct_name {
            fn meta(&self) -> &polydat::ast::NodeMeta { &self.meta }

            fn eval(
                &self,
                inputs: &[polydat::ast::Value],
                outputs: &mut [polydat::ast::Value],
            ) {
                #eval_emission
            }

            #state_impl
            #compiled_u64_impl
            #compiled_slot_impl
            #compiled_members_impl
            #jit_constants_impl
            #constant_inputs_impl
            #purity_impl
            #simd_variant_impl
            #accepts_none_impl
            #answers_none_impl
        }

        // Link-time registration via the `NodeRegistration`
        // inventory channel (library_catalog.md "Registration").
        // The build closure pulls const args from the runtime
        // `consts` slice, falling back to per-arg
        // `#[poly_default(...)]` values if the slice is short.
        const _: () = {
            // `FuncSig` is `#[non_exhaustive]`: the signature starts
            // from its constructor and sets each field this node
            // decides, commutativity through its setter because the
            // value it replaces cannot be dropped in a `const`.
            static PARAMS: &[polydat::dsl::registry::ParamSpec] = &[ #( #param_specs ),* ];
            static SIGS: &[polydat::dsl::registry::FuncSig] = &[{
                let mut sig = polydat::dsl::registry::FuncSig::new(
                    #func_name_str,
                    polydat::dsl::registry::FuncCategory::#category,
                    PARAMS,
                )
                .with_commutativity(#commutativity_field);
                sig.outputs = #output_count_lit;
                sig.description = #description_lit;
                sig.help = #help_lit;
                sig.identity = #identity_field;
                sig.variadic_ctor = #variadic_ctor_field;
                sig.arity = #arity_field;
                sig.default_resolver = #default_resolver_field;
                sig.output_type = #output_type_tokens;
                sig.output_port = #output_port_field;
                sig.output_members = #output_members_field;
                sig
            }];

            fn signatures() -> &'static [polydat::dsl::registry::FuncSig] { SIGS }

            fn build(
                _ctx: &polydat::dsl::factory::BuildContext,
                name: &str,
                _wires: &[polydat::compile::assembly::WireRef],
                _wire_types: &[polydat::ast::PortType],
                consts: &[polydat::dsl::factory::ConstArg],
            ) -> Option<Result<Box<dyn polydat::ast::PolydatNode>, String>> {
                if name != #func_name_str { return None; }
                #( #const_extracts )*
                #( #polywire_extracts )*
                #variadic_n_wires_extract
                #build_call_emission
            }

            ::polydat::inventory::submit! {
                polydat::dsl::registry::NodeRegistration {
                    signatures,
                    build,
                    validate: #validate_emission,
                }
            }
        };
    };

    Ok(result)
}

/// Split a function's `///` comments into the registered
/// `description` (the first paragraph, joined onto one line) and
/// `help` (every paragraph after it, lines kept). Each line loses
/// the one space rustdoc puts after `///`.
fn doc_text(doc_attrs: &[&syn::Attribute]) -> (String, String) {
    let mut lines: Vec<String> = Vec::new();
    for attr in doc_attrs {
        if let syn::Meta::NameValue(nv) = &attr.meta
            && let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) = &nv.value
        {
            let raw = s.value();
            lines.push(raw.strip_prefix(' ').unwrap_or(&raw).to_string());
        }
    }
    while lines.first().is_some_and(|l| l.trim().is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }
    let split = lines
        .iter()
        .position(|l| l.trim().is_empty())
        .unwrap_or(lines.len());
    let description = lines[..split]
        .iter()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join(" ");
    let rest = &lines[split..];
    let rest_start = rest
        .iter()
        .position(|l| !l.trim().is_empty())
        .unwrap_or(rest.len());
    let help = rest[rest_start..]
        .iter()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n");
    (description, help)
}

/// `snake_case` → `PascalCase` (for the generated struct name).
fn to_camel_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut up = true;
    for c in s.chars() {
        if c == '_' {
            up = true;
            continue;
        }
        if up {
            out.extend(c.to_uppercase());
            up = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// Stringify a `syn::Type` minimally — used for primitive-type
/// dispatch. Not a robust pretty-printer; only handles the
/// shapes the simple-case allows (bare path, `&str`, `String`).
fn type_to_string(ty: &Type) -> String {
    use quote::ToTokens;
    let mut s = String::new();
    for t in ty.to_token_stream() {
        s.push_str(&t.to_string());
        s.push(' ');
    }
    s.trim().to_string()
}

/// The predicate prefix `name` begins with (`is_`, `has_` or `can_`), if
/// any: a node so named answers exactly one `bool` (library_catalog.md,
/// "Predicate names").
fn predicate_prefix(name: &str) -> Option<&'static str> {
    ["is_", "has_", "can_"]
        .into_iter()
        .find(|p| name.starts_with(p))
}

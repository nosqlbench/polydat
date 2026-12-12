// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Node factory: maps Polydat function names to runtime node instances.
//!
//! `build_node` is the single construction point: the compiler turns
//! every call expression into a `Box<dyn PolydatNode>` through it, and it
//! builds through the [`NodeFactory`](crate::dsl::factories::NodeFactory)
//! that owns the function name. `ConstArg` captures assembly-time
//! constant arguments extracted from the AST.

use crate::ast::PolydatNode;
use crate::compile::assembly::WireRef;
use crate::library::identity::ConstU64;

use crate::dsl::registry;

/// Constant arguments extracted from the AST.
///
/// Holds assembly-time values (integers, floats, strings, float arrays)
/// that are baked into node constructors rather than passed as wire inputs.
///
/// `pub` visibility is required so that `NodeRegistration::build` function
/// pointers (which are `pub` fields) can name this type.
#[derive(Clone)]
pub enum ConstArg {
    /// An integer literal.
    Int(u64),
    /// A float literal.
    Float(f64),
    /// A string literal.
    Str(String),
    /// A boolean literal, `true` or `false`: the one constant a `bool`
    /// parameter takes.
    Bool(bool),
    /// Workload-list const carrier for the
    /// `Const<Vec<C>>` shape. Each inner [`ConstArg`] is one
    /// element; the macro emits the walk over the list and the
    /// per-element extraction for the element type it read out of
    /// the signature.
    List(Vec<ConstArg>),
    /// A value the compiler built and hands the node as it is.
    ///
    /// The other variants are what a literal in the source parses to.
    /// This one is for what the compiler makes: a tile's skeleton with
    /// its projection bodies already lowered, for instance. Carried as
    /// the value itself rather than as serialized text, it cannot fail
    /// to parse at node construction, and it keeps everything the
    /// compiler knows that JSON cannot carry.
    ///
    /// The receiving node names the concrete type, which
    /// [`ConstArg::as_opaque`] downcasts to.
    Opaque(std::sync::Arc<dyn std::any::Any + Send + Sync>),
}

impl std::fmt::Debug for ConstArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConstArg::Int(v) => f.debug_tuple("Int").field(v).finish(),
            ConstArg::Float(v) => f.debug_tuple("Float").field(v).finish(),
            ConstArg::Str(s) => f.debug_tuple("Str").field(s).finish(),
            ConstArg::Bool(b) => f.debug_tuple("Bool").field(b).finish(),
            ConstArg::List(l) => f.debug_tuple("List").field(l).finish(),
            // A compiler-built value has no text form, and the point
            // of carrying it opaquely is that this layer does not know
            // what it is.
            ConstArg::Opaque(_) => f.write_str("Opaque(..)"),
        }
    }
}

impl ConstArg {
    /// The value as `T`, when this is an opaque const the compiler
    /// built and `T` is the type it built.
    pub fn as_opaque<T: std::any::Any + Send + Sync>(&self) -> Option<std::sync::Arc<T>> {
        match self {
            ConstArg::Opaque(v) => v.clone().downcast::<T>().ok(),
            _ => None,
        }
    }

    /// The value as a `u64`: an integer literal, and `None` for any
    /// other kind. A float is never read as an integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            ConstArg::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The value as an `f64`: a float literal, or an integer literal
    /// that an `f64` holds exactly, widened. `None` for any other kind,
    /// and for an integer above 2^53 that would round.
    ///
    /// The widening is the one a constant slot takes: lossless, so the
    /// node is built from the number the program wrote.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ConstArg::Float(v) => Some(*v),
            ConstArg::Int(v) => {
                let wide = *v as f64;
                // `u128` holds `2^64`, the one value a `u64` rounds up
                // to that a cast back would saturate and so hide.
                (wide as u128 == u128::from(*v)).then_some(wide)
            }
            _ => None,
        }
    }

    /// The value as a `bool`: the literal `true` or `false`, which is
    /// how a program writes one. `None` for any other literal: no
    /// number is a `bool` (polydat_grammar.md §2.6).
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            ConstArg::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The value as a `&str`: a string literal, and `None` for any
    /// other kind.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            ConstArg::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Whether this constant can fill a parameter of slot type `slot`:
    /// a literal of the slot's own kind, or an integer an `f64` slot
    /// widens exactly ([`Self::as_f64`]). A list slot takes a list of
    /// elements that fit its element type, or one such element, since
    /// a variadic list parameter takes its elements one constant at a
    /// time. A compiler-built value ([`ConstArg::Opaque`]) fills a
    /// string slot, the slot an opaque parameter declares, and the
    /// node that receives it checks its type when it downcasts. No
    /// constant fills a wire.
    pub fn fits(&self, slot: crate::ast::SlotType) -> bool {
        use crate::ast::SlotType;
        match (slot, self) {
            (SlotType::Wire, _) => false,
            (SlotType::ConstU64, c) => c.as_u64().is_some(),
            (SlotType::ConstF64, c) => c.as_f64().is_some(),
            (SlotType::ConstBool, c) => c.as_bool().is_some(),
            (SlotType::ConstStr, ConstArg::Str(_) | ConstArg::Opaque(_)) => true,
            (SlotType::ConstStr, _) => false,
            (SlotType::ConstVecU64, ConstArg::List(items)) => {
                items.iter().all(|c| c.as_u64().is_some())
            }
            (SlotType::ConstVecU64, c) => c.as_u64().is_some(),
            (SlotType::ConstVecF64, ConstArg::List(items)) => {
                items.iter().all(|c| c.as_f64().is_some())
            }
            (SlotType::ConstVecF64, c) => c.as_f64().is_some(),
            (SlotType::ConstVec, ConstArg::Opaque(_)) => false,
            (SlotType::ConstVec, _) => true,
        }
    }

    /// The constant as a message names it: `integer 5`, `float 2.5`,
    /// `string "0.9"`, `list [..]`.
    pub fn describe(&self) -> String {
        match self {
            ConstArg::Int(v) => format!("integer {v}"),
            ConstArg::Float(v) => format!("float {v:?}"),
            ConstArg::Str(s) => format!("string {s:?}"),
            ConstArg::Bool(b) => format!("bool {b}"),
            ConstArg::List(items) => format!(
                "list [{}]",
                items
                    .iter()
                    .map(ConstArg::describe)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            ConstArg::Opaque(_) => "a compiler-built value".to_string(),
        }
    }

    /// Why this constant does not fill the parameter `param` of slot
    /// type `slot`, as the program is refused with it:
    /// `p expects f64, got string "0.9"`. An integer an `f64` does not
    /// hold exactly says so.
    pub fn mismatch(&self, param: &str, slot: crate::ast::SlotType) -> String {
        let why = match (slot, self) {
            (
                crate::ast::SlotType::ConstF64 | crate::ast::SlotType::ConstVecF64,
                ConstArg::Int(_),
            ) => ", which an f64 does not hold exactly",
            _ => "",
        };
        format!(
            "{param} expects {}, got {}{why}",
            slot.type_name(),
            self.describe()
        )
    }
}

/// A Rust type a constant parameter is read as: `u64`, `f64`, `bool`,
/// or `String`, each with the slot type it declares.
///
/// [`const_or`] reads a constant through it, so a validator that reads
/// a parameter gets the value the program wrote or an error, and never
/// a value made up for a literal of another kind.
pub trait ConstKind: Sized {
    /// The slot type a parameter of this type declares.
    const SLOT: crate::ast::SlotType;
    /// The constant as this type, when it is of this kind.
    fn read(arg: &ConstArg) -> Option<Self>;
}

impl ConstKind for u64 {
    const SLOT: crate::ast::SlotType = crate::ast::SlotType::ConstU64;
    fn read(arg: &ConstArg) -> Option<Self> {
        arg.as_u64()
    }
}

impl ConstKind for f64 {
    const SLOT: crate::ast::SlotType = crate::ast::SlotType::ConstF64;
    fn read(arg: &ConstArg) -> Option<Self> {
        arg.as_f64()
    }
}

impl ConstKind for bool {
    const SLOT: crate::ast::SlotType = crate::ast::SlotType::ConstBool;
    fn read(arg: &ConstArg) -> Option<Self> {
        arg.as_bool()
    }
}

impl ConstKind for String {
    const SLOT: crate::ast::SlotType = crate::ast::SlotType::ConstStr;
    fn read(arg: &ConstArg) -> Option<Self> {
        arg.as_str().map(str::to_string)
    }
}

/// The constant at `index` of `consts` as `T`: `default` when the call
/// leaves it out, and an error naming `param` when it is of another
/// kind ([`ConstArg::mismatch`]).
///
/// What a node's validator reads its parameters with. The factory
/// refuses a constant of the wrong kind before any validator runs
/// ([`build_node`]), so the error is for a validator called directly.
pub fn const_or<T: ConstKind>(
    consts: &[ConstArg],
    index: usize,
    param: &str,
    default: T,
) -> Result<T, String> {
    match consts.get(index) {
        None => Ok(default),
        Some(arg) => T::read(arg).ok_or_else(|| arg.mismatch(param, T::SLOT)),
    }
}

/// What the compiler tells a node factory about the node it is building:
/// the bindings under construction when the node was asked for, and the
/// program tree's resource scope.
///
/// Every factory receives one ([`crate::dsl::registry::NodeBuildFn`]).
/// A factory that records attribution reads [`Self::binding`]:
/// `rate_adj := control_set("rate", target)` builds `control_set` with
/// `binding()` equal to `Some("rate_adj")`. A node built inside another
/// binding's construction sees the whole chain in [`Self::bindings`],
/// outermost first: an argument that is itself a call compiles as an
/// intermediate binding the compiler names after its enclosing one
/// (`x := f(control_set("r", t))` builds `control_set` under
/// `["x", "x__anon_0"]`), and a module body's bindings compile under the
/// binding that called the module. The context is a value the compiler
/// hands down, so attribution is exact under nesting and on any thread.
///
/// A node that looks up a host resource when it evaluates keeps a clone
/// of [`Self::resources`] (resource.rs).
///
/// A `#[polydat_node]` node reads the context through a setup that
/// names `ctx` first, `#[poly_const(setup, from = (ctx, key))]`, whose
/// function takes `&BuildContext` and returns what the node keeps;
/// the macro's `new()` then takes the context as its first argument.
/// A caller building such a node directly passes
/// [`BuildContext::with_binding`] or [`BuildContext::new`].
#[derive(Clone, Debug, Default)]
pub struct BuildContext {
    bindings: Vec<String>,
    resources: crate::resource::ResourceScope,
}

impl BuildContext {
    /// A context for a node built under `bindings` (outermost first) in
    /// the program tree whose resource scope is `resources`.
    pub fn new(bindings: Vec<String>, resources: crate::resource::ResourceScope) -> Self {
        Self {
            bindings,
            resources,
        }
    }

    /// A context for a node built by the binding `name` alone, in a
    /// tree of its own with no accessor installed: what a host's test
    /// passes to build a node that records its binding.
    pub fn with_binding(name: impl Into<String>) -> Self {
        Self::new(vec![name.into()], crate::resource::ResourceScope::new())
    }

    /// The binding whose construction built the node: the innermost of
    /// [`Self::bindings`]. `None` for a node built outside any binding,
    /// such as one a caller builds directly with [`build_node`].
    pub fn binding(&self) -> Option<&str> {
        self.bindings.last().map(String::as_str)
    }

    /// Every binding under construction when the node was built,
    /// outermost first.
    pub fn bindings(&self) -> &[String] {
        &self.bindings
    }

    /// The resource scope of the program tree the node belongs to.
    pub fn resources(&self) -> &crate::resource::ResourceScope {
        &self.resources
    }
}

/// Build the node `func` takes for the given wires, their types, and
/// constant arguments, through the registry; an unknown function or a
/// mismatched signature is an error naming it. `ctx` reaches the
/// factory unchanged.
///
/// Every node is built here, and built by the factory whose signatures
/// list `func` ([`registry::factories`]): the parameters' declared
/// constraints are checked, then the factory's
/// [`validate`](crate::dsl::factories::NodeFactory::validate), then its
/// [`build`](crate::dsl::factories::NodeFactory::build). An overloaded
/// `func` builds the form `wire_types` resolve it to, and is refused
/// where the types have none ([`registry::resolve_call`]).
pub fn build_node(
    ctx: &BuildContext,
    func: &str,
    wires: &[WireRef],
    wire_types: &[crate::ast::PortType],
    consts: &[ConstArg],
) -> Result<Box<dyn PolydatNode>, String> {
    let func = registry::resolve_call(func, wire_types)?;
    for factory in registry::factories() {
        // The signatures say which factory owns `func`; validation runs
        // before construction, so a constructor never sees a constant
        // its validator would refuse.
        let Some(sig) = factory.signatures().iter().find(|s| s.name == func) else {
            continue;
        };
        // Each constant is of its parameter's type before anything
        // reads it: a constraint or a validator that read a string as
        // the number 0 would judge a value the program never wrote.
        if let Err(msg) = check_const_kinds(sig, consts) {
            return Err(format!("bad constant {func}: {msg}"));
        }
        // Per-parameter constraints ("must be in [0,1]", "must be one
        // of {2,8,10,16}", "spec must parse").
        if let Err(msg) = check_param_constraints(sig, consts) {
            return Err(format!("bad constant {func}: {msg}"));
        }
        // The factory's own relational and cross-parameter rules
        // (`n_of`'s n ≤ m).
        if let Err(reason) = factory.validate(func, consts) {
            return Err(format!("bad constant {func}: {reason}"));
        }
        let node = factory.build(ctx, func, wires, wire_types, consts)?;
        let outputs: Vec<crate::ast::PortType> = node.meta().outs.iter().map(|p| p.typ).collect();
        if let Some(refusal) = registry::predicate_refusal(func, &outputs) {
            return Err(refusal);
        }
        return Ok(node);
    }

    let mut msg = format!("unknown function: '{func}'\n");
    if let Some(suggestion) = registry::suggest_function(func) {
        msg.push_str(&format!("\n  Did you mean '{suggestion}'?"));
    }
    msg.push_str("\n\n  This function is not registered in the wiring function library.");
    msg.push_str("\n  See the registered wiring functions for the available names.");
    Err(msg)
}

/// The node a variadic signature builds for `wire_count` wires: its
/// identity element for none, its variadic constructor otherwise. A
/// signature that is not variadic, or has neither, builds nothing and
/// is an error naming the function.
pub(crate) fn variadic_node(
    sig: &registry::FuncSig,
    wire_count: usize,
) -> Result<Box<dyn PolydatNode>, String> {
    let func = sig.name;
    if !sig.is_variadic() {
        return Err(format!(
            "'{func}' is registered, but its registration builds no node for it"
        ));
    }
    if wire_count == 0 {
        return match sig.identity {
            Some(id) => Ok(Box::new(ConstU64::new(id))),
            None => Err(format!(
                "variadic function '{func}' requires at least one input"
            )),
        };
    }
    match sig.variadic_ctor {
        Some(ctor) => Ok(ctor(wire_count)),
        None => Err(format!(
            "variadic function '{func}' is registered without a variadic constructor"
        )),
    }
}

/// Refuse a constant whose kind does not fit the parameter it fills
/// ([`ConstArg::fits`]), naming the parameter, its type, and the
/// literal: `p expects f64, got string "0.9"`.
///
/// The constants fill the signature's constant parameters in order.
/// Past them, a signature whose trailing constants repeat
/// ([`Arity::VariadicConsts`](registry::Arity::VariadicConsts)) gives
/// each further one its last constant parameter's type, and one with a
/// repeating group ([`Arity::VariadicGroup`](registry::Arity::VariadicGroup))
/// the group's constant slots in turn. A constant past a fixed
/// signature is not checked here; nothing reads it.
fn check_const_kinds(sig: &registry::FuncSig, consts: &[ConstArg]) -> Result<(), String> {
    use crate::ast::SlotType;
    let declared: Vec<(&str, SlotType)> = sig
        .params
        .iter()
        .filter(|p| p.slot_type.is_const())
        .map(|p| (p.name, p.slot_type))
        .collect();
    let group: Vec<SlotType> = match sig.arity {
        registry::Arity::VariadicGroup { group, .. } => {
            group.iter().copied().filter(|s| s.is_const()).collect()
        }
        _ => Vec::new(),
    };
    for (i, arg) in consts.iter().enumerate() {
        let (name, slot) = match declared.get(i) {
            Some(&(name, slot)) => (name.to_string(), slot),
            None => match sig.arity {
                registry::Arity::VariadicConsts { .. } => match declared.last() {
                    Some(&(name, slot)) => (name.to_string(), slot),
                    None => continue,
                },
                registry::Arity::VariadicGroup { .. } if !group.is_empty() => {
                    let k = i - declared.len();
                    (format!("constant {}", i + 1), group[k % group.len()])
                }
                _ => continue,
            },
        };
        if !arg.fits(slot) {
            return Err(arg.mismatch(&name, slot));
        }
    }
    Ok(())
}

/// Walk `sig.params`, applying every declared `ConstConstraint`
/// to the corresponding positional `ConstArg`. Parameters with no
/// constraint are skipped; missing optional arguments are skipped
/// (the `required` flag handles mandatory presence elsewhere).
fn check_param_constraints(
    sig: &crate::dsl::registry::FuncSig,
    consts: &[ConstArg],
) -> Result<(), String> {
    use crate::ast::SlotType;
    // Const args appear in positional order, but `sig.params`
    // mixes wire and const slots. Walk both in lockstep, pulling
    // const args from a separate counter.
    let mut const_idx = 0usize;
    for spec in sig.params {
        if matches!(spec.slot_type, SlotType::Wire) {
            continue;
        }
        // A function a parameter takes is checked by its shape when
        // the call is compiled; the constraint judges the parameter's
        // other values.
        if let Some(constraint) = &spec.constraint
            && let Some(arg) = consts.get(const_idx)
            && !(spec.function.is_some() && matches!(arg, ConstArg::Opaque(_)))
        {
            constraint.check(arg, spec.name)?;
        }
        const_idx += 1;
    }
    Ok(())
}

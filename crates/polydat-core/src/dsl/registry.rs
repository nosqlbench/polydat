// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Function registry: known function signatures for DSL validation.
//!
//! Each registered function declares its name, category, expected wire
//! inputs, constant parameters, output count, and variadic behavior.
//! The compiler uses this to validate calls at parse time and to
//! generically dispatch variadic functions.
//!
//! Categories are a type-safe enum — every function must declare one.
//! Categories group the registry for listings (`by_category`). The
//! stdlib files carry a `// @category: Name` line for readers;
//! `FuncCategory::parse` maps that text but no compile path consumes
//! it.
//!
//! Signatures are owned by their respective node modules. This file
//! defines the shared types and the collector function.

pub use crate::ast::CompileLevel;
use crate::compile::assembly::WireRef;
use crate::dsl::factories::NodeFactory;

/// Builder for a node module: `(build context, name, wires, resolved
/// wire port types, const args) -> Some(Ok(node)) / Some(Err(msg))`,
/// or `None` when the name isn't handled by this module. The build
/// context carries the bindings under construction and the program
/// tree's resource scope ([`crate::dsl::factory::BuildContext`]).
pub type NodeBuildFn = fn(
    &crate::dsl::factory::BuildContext,
    &str,
    &[WireRef],
    &[crate::ast::PortType],
    &[crate::dsl::factory::ConstArg],
) -> Option<Result<Box<dyn crate::ast::PolydatNode>, String>>;

/// A node module's registration: signatures + builder.
///
/// Each node module submits one of these at link time via `inventory::submit!`.
/// The runtime collects all submissions to build the function registry and
/// dispatch table without any explicit module list.
///
/// A registration is a [`NodeFactory`]: its `build` is the factory's
/// body, and the registry builds its nodes through that factory as it
/// builds every other node ([`crate::dsl::factory::build_node`]).
pub struct NodeRegistration {
    /// Returns the static slice of `FuncSig` entries for this module.
    pub signatures: fn() -> &'static [FuncSig],
    /// Builds a node for the given function name: the body of this
    /// registration's [`NodeFactory::build`].
    ///
    /// Returns `Some(Ok(node))` / `Some(Err(msg))` for a name it
    /// builds, and `None` for one it leaves to its signature: a
    /// variadic function then gets its signature's identity element or
    /// variadic constructor, and any other name is an unknown function.
    ///
    /// `wire_types[i]` is the resolved [`crate::ast::PortType`] of
    /// `wires[i]` — the output type of the upstream node feeding
    /// that wire input. Modules that build type-polymorphic nodes
    /// (e.g. `log_info`, whose output type equals its input type)
    /// read this to construct the node with the correct port
    /// types. Modules whose nodes have type-fixed signatures can
    /// ignore the slice. When the assembler can't resolve a
    /// wire's type (forward reference, dangling), the slot
    /// defaults to [`crate::ast::PortType::U64`].
    pub build: NodeBuildFn,
    /// Optional assembly-time validator for this module's constants.
    ///
    /// The factory calls this **before** `build` whenever the name
    /// matches one of this module's functions. Returning `Err` makes
    /// the compile fail with a structured `bad constant` error, so
    /// the node itself never sees a malformed literal and can keep
    /// its constructor and `eval()` branch-free.
    pub validate: Option<crate::dsl::const_constraints::NodeValidator>,
}

inventory::collect!(NodeRegistration);

impl NodeFactory for NodeRegistration {
    fn signatures(&self) -> &[FuncSig] {
        (self.signatures)()
    }

    fn validate(&self, name: &str, consts: &[crate::dsl::factory::ConstArg]) -> Result<(), String> {
        match self.validate {
            Some(validator) => validator(name, consts),
            None => Ok(()),
        }
    }

    /// The registered builder's node. A builder that declines a name its
    /// signatures list leaves a variadic function to its signature: the
    /// identity element for no wires, the variadic constructor otherwise.
    fn build(
        &self,
        ctx: &crate::dsl::factory::BuildContext,
        name: &str,
        wires: &[WireRef],
        wire_types: &[crate::ast::PortType],
        consts: &[crate::dsl::factory::ConstArg],
    ) -> Result<Box<dyn crate::ast::PolydatNode>, String> {
        if let Some(result) = (self.build)(ctx, name, wires, wire_types, consts) {
            return result;
        }
        let sig = (self.signatures)().iter().find(|s| s.name == name);
        match sig {
            Some(sig) => crate::dsl::factory::variadic_node(sig, wires.len()),
            None => Err(format!("unknown function: '{name}'")),
        }
    }
}

/// A host's own [`NodeFactory`], linked into the registry.
///
/// A host submits one at link time, as a node module submits its
/// [`NodeRegistration`]:
///
/// ```ignore
/// static FACTORY: MyFactory = MyFactory;
/// polydat::inventory::submit! {
///     polydat::dsl::registry::FactoryRegistration { factory: &FACTORY }
/// }
/// ```
///
/// The registry lists the factory's signatures and builds every call to
/// one of them through its `build`, on every engine.
pub struct FactoryRegistration {
    /// The factory.
    pub factory: &'static dyn NodeFactory,
}

inventory::collect!(FactoryRegistration);

/// Every factory linked into the registry: each node module's
/// [`NodeRegistration`], then each host [`FactoryRegistration`]. A
/// function name belongs to the first factory whose signatures list it.
pub fn factories() -> impl Iterator<Item = &'static dyn NodeFactory> {
    inventory::iter::<NodeRegistration>
        .into_iter()
        .map(|reg| reg as &'static dyn NodeFactory)
        .chain(
            inventory::iter::<FactoryRegistration>
                .into_iter()
                .map(|reg| reg.factory),
        )
}

/// A function name that stands for one node per argument type, as
/// `vec_dot` stands for `vec_dot_f32` and `vec_dot_f64`
/// (polydat_grammar.md §18.1, `T-Call-OverloadResolve`).
///
/// A call to the name builds, among the forms every operand reaches by
/// its own type or through a lossless adapter, the one agreeing with
/// the most of the call's wire types, position by position, and the
/// earliest such form when several agree with as many
/// ([`Overload::resolve`]). The assembler's adapters then reach the
/// form's other ports, as they reach any node's. So `vec_scale(v, 2)`
/// over a `vec_f64` builds the f64 form and widens the integer, and
/// `vec_dot(a_f64, b_f32)` builds the f64 form and widens `b`, rather
/// than narrowing an operand to reach a form. The first form is the one
/// the name meant before it had others, so operands that reach every
/// form equally build it, and a program that compiled against the name
/// still does. A node module submits one at
/// link time:
///
/// ```ignore
/// polydat::inventory::submit! {
///     Overload::new(
///         "vec_dot",
///         &[
///             OverloadForm::new(&[PortType::VecF32, PortType::VecF32], "vec_dot_f32"),
///             OverloadForm::new(&[PortType::VecF64, PortType::VecF64], "vec_dot_f64"),
///         ],
///     )
/// }
/// ```
///
/// Every form takes the same parameters in the same order, each a wire
/// or a constant as in every other form, so the name's parameters are
/// those of any form; only the types differ, a wire's and a constant's
/// being the form's own (`clamp_u64`'s bounds are `u64`s, `clamp_f64`'s
/// `f64`s).
///
/// Built with [`Overload::new`], a `const fn`, so a field added later
/// does not break the hosts that submit one.
#[non_exhaustive]
pub struct Overload {
    /// The name programs call.
    pub name: &'static str,
    /// The forms the name resolves to, the default first.
    pub forms: &'static [OverloadForm],
    /// Whether the forms are variadic: each form's one wire type is the
    /// type of every wire a call passes, however many
    /// ([`Overload::variadic`]).
    pub variadic: bool,
    /// How a call's wire types choose a form ([`OverloadRule`]).
    pub rule: OverloadRule,
}

/// How an [`Overload`] chooses the form a call builds from its wires'
/// types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OverloadRule {
    /// The form agreeing with the most wire types among those every
    /// wire reaches ([`Overload::new`]).
    Agreement,
    /// The form of the wires' operator family (polydat_grammar.md
    /// §6.2), the rule an operator follows ([`Overload::variadic`],
    /// [`Overload::by_family`]).
    Family,
    /// The form whose first wire type is the first wire's own, as a
    /// list's lane chooses `vec_len_i32` for a `vec_i32`
    /// ([`Overload::by_lane`]); the [`Self::Agreement`] form when no
    /// form's first wire has that type.
    Lane,
}

/// One form of an [`Overload`]: the registered function a call builds
/// when its wires have these types. Built with [`OverloadForm::new`].
#[non_exhaustive]
pub struct OverloadForm {
    /// The port types of the form's wire inputs, in order.
    pub wires: &'static [crate::ast::PortType],
    /// The registered function this form builds.
    pub func: &'static str,
}

impl OverloadForm {
    /// The form that builds `func` for wires of the types `wires`.
    pub const fn new(wires: &'static [crate::ast::PortType], func: &'static str) -> Self {
        Self { wires, func }
    }
}

inventory::collect!(Overload);

impl Overload {
    /// The overloaded name `name` of `forms`, the default first. A
    /// node module submits it with `inventory::submit!`.
    pub const fn new(name: &'static str, forms: &'static [OverloadForm]) -> Self {
        Self {
            name,
            forms,
            variadic: false,
            rule: OverloadRule::Agreement,
        }
    }

    /// The overloaded name `name` of `forms`, the default first, each
    /// form listing its wires in order, chosen by its wires' operator
    /// family as [`Self::variadic`] chooses: the form whose first wire
    /// type is the family's (`u64`, `i64` or `f64`), and a `u64` beside
    /// a signed integer or a 128-bit integer refused. `clamp` is one:
    /// `clamp(i, 0, 5)` over an `i64` builds `clamp_i64`, and its
    /// constants are the form's.
    pub const fn by_family(name: &'static str, forms: &'static [OverloadForm]) -> Self {
        Self {
            name,
            forms,
            variadic: false,
            rule: OverloadRule::Family,
        }
    }

    /// The overloaded name `name` of `forms`, the default first, chosen
    /// by the type of a call's first wire: the form whose first wire
    /// type is that type, as `vec_len` over a `vec_i8` builds
    /// `vec_len_i8`, so a list is read in its own lane and never
    /// converted to another to reach a form. A first wire no form
    /// lists resolves as [`Self::new`] resolves it.
    pub const fn by_lane(name: &'static str, forms: &'static [OverloadForm]) -> Self {
        Self {
            name,
            forms,
            variadic: false,
            rule: OverloadRule::Lane,
        }
    }

    /// The overloaded name `name` of variadic `forms`, the default
    /// first: each form lists one wire type, which every wire of a call
    /// takes, as `min` does over `min_u64`, `min_i64` and `min_f64`.
    ///
    /// A variadic name resolves by its wires' family, the rule an
    /// operator follows (polydat_grammar.md §6.2): the form typed
    /// `u64` over unsigned integers and `bool`s, `i64` over integers
    /// `i64` holds with one signed, `f64` beside a float. A `u64`
    /// beside a signed integer, and a 128-bit integer, are refused
    /// ([`Self::resolve`]). A program's call and a host's call by name
    /// read the same rule, so they build the same form and refuse the
    /// same types in the same words; a program's lowering also reads a
    /// constant `u64` that `i64` holds as signed, which a host's wire
    /// types cannot say.
    pub const fn variadic(name: &'static str, forms: &'static [OverloadForm]) -> Self {
        Self {
            name,
            forms,
            variadic: true,
            rule: OverloadRule::Family,
        }
    }

    /// The type form `form` declares for each of `count` wires: its
    /// wires in order, or its one type for every wire when the forms
    /// are variadic.
    fn declared<'f>(
        &self,
        form: &'f OverloadForm,
        count: usize,
    ) -> Box<dyn Iterator<Item = &'f crate::ast::PortType> + 'f> {
        if self.variadic {
            Box::new(form.wires.iter().cycle().take(count))
        } else {
            Box::new(form.wires.iter())
        }
    }

    /// The function a call whose wires have `wire_types` builds, or
    /// why the call has none.
    ///
    /// A variadic name ([`Self::variadic`]) and one built with
    /// [`Self::by_family`] build the form of their wires' family
    /// (polydat_grammar.md §6.2), and refuse a `u64`
    /// beside a signed integer and a 128-bit integer with the words a
    /// program's call is refused with: `min(u64, i64)` is refused, as
    /// `min(a, b)` over a `u64` and an `i64` is.
    ///
    /// A name built with [`Self::by_lane`] builds the form whose first
    /// wire type is its first wire's.
    ///
    /// Any other name builds, among the forms every wire reaches, by
    /// its own type or through a lossless adapter ([`auto_adapter`]),
    /// the one agreeing with the most of the wire types, the earliest
    /// among equals. So `vec_dot(a_f64, b_f32)` builds the f64 form and
    /// widens `b`, rather than narrowing `a`. When no form is reachable
    /// so, the form agreeing with the most wire types, the earliest
    /// among equals, and the assembler names the operand it cannot
    /// connect.
    ///
    /// [`auto_adapter`]: crate::compile::assembly::auto_adapter
    pub fn resolve(
        &self,
        wire_types: &[crate::ast::PortType],
    ) -> Result<&'static str, OverloadError> {
        match self.rule {
            OverloadRule::Family => {
                let family = crate::dsl::family::Family::of(wire_types);
                if let Some(why) = family.refusal(&self.shown(wire_types)) {
                    return Err(why);
                }
                return Ok(self.family_form(family));
            }
            OverloadRule::Lane => {
                if let Some(form) = wire_types
                    .first()
                    .and_then(|lane| self.forms.iter().find(|f| f.wires.first() == Some(lane)))
                {
                    return Ok(form.func);
                }
            }
            OverloadRule::Agreement => {}
        }
        let count = wire_types.len();
        let agreement = |form: &OverloadForm| {
            self.declared(form, count)
                .zip(wire_types)
                .filter(|(declared, given)| declared == given)
                .count()
        };
        let reachable = |form: &OverloadForm| {
            self.declared(form, count)
                .zip(wire_types)
                .all(|(declared, given)| {
                    declared == given
                        || crate::compile::assembly::auto_adapter(*given, *declared).is_some()
                })
        };
        let best_of = |forms: &mut dyn Iterator<Item = &'static OverloadForm>| {
            let mut best: Option<&'static OverloadForm> = None;
            for form in forms {
                if best.is_none_or(|b| agreement(form) > agreement(b)) {
                    best = Some(form);
                }
            }
            best
        };
        Ok(best_of(&mut self.forms.iter().filter(|f| reachable(f)))
            .or_else(|| best_of(&mut self.forms.iter()))
            .map_or(self.forms[0].func, |form| form.func))
    }

    /// Whether the overload's forms differ by their first wire alone, an
    /// unsigned integer in one and a `bool` in the other: a selection
    /// whose first argument is a condition (`select`, `select_u64`, …).
    /// A program's call reads a condition of any other type for its
    /// truth (polydat_grammar.md §7.2), an explicit conversion, so the
    /// condition reaches the `bool` form as written: no implicit
    /// conversion to `bool` exists (type_system.md §3).
    pub(crate) fn conditioned(&self) -> bool {
        let first = |f: &OverloadForm| f.wires.first().copied();
        self.forms.len() == 2
            && first(&self.forms[0]) == Some(crate::ast::PortType::U64)
            && first(&self.forms[1]) == Some(crate::ast::PortType::Bool)
            && self.forms[0].wires.get(1..) == self.forms[1].wires.get(1..)
    }

    /// The form of a variadic name for `family`: the one whose wire type
    /// is the family's (`Family::form_type`), `u64` for a family with
    /// no number of its own, whose wires the assembler converts or
    /// refuses at the form's ports; the first form when no form has
    /// that type. A refused family is refused before this is asked.
    pub(crate) fn family_form(&self, family: crate::dsl::family::Family) -> &'static str {
        let ty = family.form_type();
        self.forms
            .iter()
            .find(|form| form.wires.first() == Some(&ty))
            .unwrap_or(&self.forms[0])
            .func
    }

    /// The call as a refusal shows it: the name over its wires' types,
    /// `min(u64, i64)`.
    fn shown(&self, wire_types: &[crate::ast::PortType]) -> String {
        let types: Vec<&str> = wire_types.iter().map(|t| t.to_keyword()).collect();
        format!("{}({})", self.name, types.join(", "))
    }

    /// The signature of the first form, which a call to the name is
    /// checked against before its wire types are known: every form
    /// shares its parameters. Its `name` is the form's, such as
    /// `vec_dot_f32`, not the overload's. `None` only when the first
    /// form names no registered function.
    pub fn signature(&self) -> Option<&'static FuncSig> {
        lookup_registered(self.forms[0].func)
    }

    /// The category the name is listed under: its first form's, or
    /// [`FuncCategory::Uncategorised`] when the first form names no
    /// registered function.
    pub fn category(&self) -> FuncCategory {
        self.signature()
            .map_or(FuncCategory::Uncategorised, |sig| sig.category)
    }
}

/// Every overloaded name linked into the registry.
pub fn overloads() -> impl Iterator<Item = &'static Overload> {
    inventory::iter::<Overload>.into_iter()
}

/// The overloaded name `name`, if it is one.
pub fn overload(name: &str) -> Option<&'static Overload> {
    overloads().find(|o| o.name == name)
}

/// The function a call to `name` with wires of `wire_types` builds:
/// the resolved form when `name` is an [`Overload`], `name` itself
/// otherwise; or why an overloaded name has no form for the types
/// ([`Overload::resolve`]).
pub fn resolve_call<'a>(
    name: &'a str,
    wire_types: &[crate::ast::PortType],
) -> Result<&'a str, OverloadError> {
    match overload(name) {
        Some(o) => o.resolve(wire_types),
        None => Ok(name),
    }
}

/// Why an overloaded name has no form for a call's wire types
/// ([`Overload::resolve`], [`resolve_call`]). A program's refusal puts
/// the line and column in front of the text.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverloadError {
    /// An operand is a 128-bit integer, which no operator takes.
    Wide {
        /// The call, as `name(type, ...)`.
        call: String,
        /// The 128-bit operand's type.
        ty: crate::ast::PortType,
    },
    /// The operands are a `u64` and a signed integer, and no integer
    /// type holds every value of both.
    Unmixable {
        /// The call, as `name(type, ...)`.
        call: String,
        /// The unsigned operand's type.
        unsigned: crate::ast::PortType,
        /// The signed operand's type.
        signed: crate::ast::PortType,
    },
}

impl std::fmt::Display for OverloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OverloadError::Wide { call, ty } => write!(
                f,
                "`{call}` has no node: {} is a 128-bit integer, which no operator takes. \
                 Convert it where it fits a narrower integer, or compute it with a node \
                 that takes it.",
                ty.to_keyword()
            ),
            OverloadError::Unmixable {
                call,
                unsigned,
                signed,
            } => write!(
                f,
                "`{call}` is over a {} and an {}, and no integer type holds every value \
                 of both. Convert one: `to_i64(x)` reads a `u64` as an `i64` and fails \
                 above `i64::MAX`; `x as f64` computes in `f64`.",
                unsigned.to_keyword(),
                signed.to_keyword()
            ),
        }
    }
}

impl std::error::Error for OverloadError {}

impl From<OverloadError> for String {
    fn from(e: OverloadError) -> Self {
        e.to_string()
    }
}

/// Every overloaded name, grouped by its [`Overload::category`] in
/// display order and sorted by name within a category: the names
/// [`by_category`] leaves out, since it lists registered functions.
/// A listing of what a program can call shows both.
///
/// An overload whose first form names no registered function is
/// listed under [`FuncCategory::Uncategorised`], last; nothing can call
/// it, and [`unlisted_overloads`] names those registration errors.
pub fn overloads_by_category() -> Vec<(FuncCategory, Vec<&'static Overload>)> {
    let mut groups: std::collections::HashMap<FuncCategory, Vec<&'static Overload>> =
        std::collections::HashMap::new();
    for o in overloads() {
        groups.entry(o.category()).or_default().push(o);
    }
    FuncCategory::display_order()
        .iter()
        .filter_map(|cat| {
            groups.remove(cat).map(|mut names| {
                names.sort_unstable_by_key(|o| o.name);
                (*cat, names)
            })
        })
        .collect()
}

/// Every overload whose first form names no registered function,
/// sorted by name: a registration error, such as a misspelled form or
/// a form whose module is not linked. [`lookup`] answers `None` for
/// these names and [`overloads_by_category`] lists them under
/// [`FuncCategory::Uncategorised`], so a host checks that this is
/// empty, in a test or at startup, to find its own broken
/// registrations.
pub fn unlisted_overloads() -> Vec<&'static Overload> {
    let mut unlisted: Vec<_> = overloads().filter(|o| o.signature().is_none()).collect();
    unlisted.sort_unstable_by_key(|o| o.name);
    unlisted
}

/// Register a node module's signatures and builder with the Polydat runtime.
///
/// Place this call at module scope in each node module. The inventory crate
/// arranges for the registration to run before `main` so that `registry()`
/// and `build_node()` see all entries.
///
/// Two forms:
///
/// - `register_nodes!(signatures, build_node)` — no assembly-time
///   validation. The builder is responsible for handling any bad
///   input itself (usually by trusting the caller or panicking).
/// - `register_nodes!(signatures, build_node, validate_node)` — the
///   factory calls `validate_node(name, consts)` before `build_node`.
///   Use this to declare [`ConstConstraint`]-style checks so
///   constructors can stay infallible.
///
/// [`ConstConstraint`]: crate::dsl::const_constraints::ConstConstraint
#[macro_export]
macro_rules! register_nodes {
    ($sigs:expr, $builder:expr) => {
        $crate::inventory::submit! {
            $crate::dsl::registry::NodeRegistration {
                signatures: $sigs,
                build: $builder,
                validate: None,
            }
        }
    };
    ($sigs:expr, $builder:expr, $validator:expr) => {
        $crate::inventory::submit! {
            $crate::dsl::registry::NodeRegistration {
                signatures: $sigs,
                build: $builder,
                validate: Some($validator),
            }
        }
    };
}

/// Functional category for a Polydat node function.
///
/// Every native node and stdlib module belongs to exactly one category.
/// Categories group the registry for listings (`by_category`) and provide
/// semantic organization for documentation and discovery.
///
/// The set grows as the library does, so a `match` over it outside
/// this crate needs a `_` arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FuncCategory {
    /// Core deterministic hashing.
    Hashing,
    /// Integer arithmetic with constant parameters.
    Arithmetic,
    /// Comparison and selection: ==, !=, <, >, <=, >=, if(...).
    /// Comparison and logic nodes answer a `bool`; select nodes pick
    /// between two operand values by a `bool` or an unsigned integer
    /// condition.
    Comparison,
    /// Variadic N-ary operations (sum, product, min, max).
    Variadic,
    /// Type conversions between u64, f64, String, etc.
    Conversions,
    /// Statistical distribution LUT builders and samplers.
    Distributions,
    /// Date and time generation and decomposition.
    Datetime,
    /// HTML, URL, hex, base64 encoding/decoding.
    Encoding,
    /// Linear interpolation, range mapping, quantization.
    Interpolation,
    /// Trigonometric and mathematical functions (sin, cos, sqrt, etc.).
    Math,
    /// Probability modeling: coins, selection, conditionals.
    Probability,
    /// Weighted categorical selection.
    Weighted,
    /// Printf-style and structured string formatting.
    Formatting,
    /// String generation: combinations, number words.
    String,
    /// JSON construction, serialization, merging.
    Json,
    /// Byte buffer construction and manipulation.
    ByteBuffers,
    /// Cryptographic and non-cryptographic digests.
    Digest,
    /// Coherent noise: Perlin, simplex.
    Noise,
    /// Regular expression matching and substitution.
    Regex,
    /// Bijective permutations and shuffles.
    Permutation,
    /// Real-world data: names, places, codes.
    RealData,
    /// Non-deterministic context: wall clock, counters.
    Context,
    /// Debugging and introspection.
    Diagnostic,
    /// File-based data access: CSV, JSONL, text files.
    Data,
    /// No category: an [`Overload`] whose first form names no
    /// registered function, listed here by [`overloads_by_category`]
    /// so a listing shows the broken registration instead of leaving
    /// it out ([`unlisted_overloads`]). No registered function has it.
    Uncategorised,
}

impl FuncCategory {
    /// Display name for the category (used in describe output).
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Hashing => "Hashing",
            Self::Arithmetic => "Arithmetic",
            Self::Comparison => "Comparison",
            Self::Variadic => "Variadic",
            Self::Conversions => "Conversions",
            Self::Distributions => "Distributions",
            Self::Datetime => "Datetime",
            Self::Encoding => "Encoding",
            Self::Interpolation => "Interpolation",
            Self::Math => "Math",
            Self::Probability => "Probability",
            Self::Weighted => "Weighted",
            Self::Formatting => "Formatting",
            Self::String => "String",
            Self::Json => "JSON",
            Self::ByteBuffers => "Byte Buffers",
            Self::Digest => "Digest",
            Self::Noise => "Noise",
            Self::Regex => "Regex",
            Self::Permutation => "Permutation",
            Self::RealData => "Real Data",
            Self::Context => "Context",
            Self::Diagnostic => "Diagnostic",
            Self::Data => "Data",
            Self::Uncategorised => "Uncategorised",
        }
    }

    /// Parse a category name from a string (case-insensitive): the
    /// text of a stdlib file's `// @category: Name` line. No compile
    /// path consumes it.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "hashing" => Some(Self::Hashing),
            "arithmetic" => Some(Self::Arithmetic),
            "comparison" | "compare" => Some(Self::Comparison),
            "variadic" => Some(Self::Variadic),
            "conversions" | "conversion" => Some(Self::Conversions),
            "distributions" | "distribution" => Some(Self::Distributions),
            "datetime" | "date" | "time" => Some(Self::Datetime),
            "encoding" => Some(Self::Encoding),
            "interpolation" | "lerp" => Some(Self::Interpolation),
            "math" | "trig" | "trigonometry" => Some(Self::Math),
            "probability" => Some(Self::Probability),
            "weighted" => Some(Self::Weighted),
            "formatting" | "format" | "printf" => Some(Self::Formatting),
            "string" | "strings" => Some(Self::String),
            "json" => Some(Self::Json),
            "byte buffers" | "bytebuffers" | "bytes" => Some(Self::ByteBuffers),
            "digest" => Some(Self::Digest),
            "noise" => Some(Self::Noise),
            "regex" => Some(Self::Regex),
            "permutation" | "shuffle" => Some(Self::Permutation),
            "real data" | "realdata" | "realer" => Some(Self::RealData),
            "context" => Some(Self::Context),
            "diagnostic" | "diagnostics" | "debug" => Some(Self::Diagnostic),
            "data" | "datafile" | "csv" | "jsonl" => Some(Self::Data),
            "uncategorised" | "uncategorized" => Some(Self::Uncategorised),
            _ => None,
        }
    }

    /// Canonical ordering for display (same order as the enum definition).
    pub fn display_order() -> &'static [Self] {
        &[
            Self::Hashing,
            Self::Arithmetic,
            Self::Comparison,
            Self::Variadic,
            Self::Conversions,
            Self::Distributions,
            Self::Datetime,
            Self::Encoding,
            Self::Interpolation,
            Self::Math,
            Self::Probability,
            Self::Weighted,
            Self::Formatting,
            Self::String,
            Self::Json,
            Self::ByteBuffers,
            Self::Digest,
            Self::Noise,
            Self::Regex,
            Self::Permutation,
            Self::RealData,
            Self::Context,
            Self::Diagnostic,
            Self::Data,
            Self::Uncategorised,
        ]
    }
}

// ---------------------------------------------------------------------------
// Unified parameter specification (library_catalog.md, "Shapes")
// ---------------------------------------------------------------------------

use crate::ast::SlotType;

/// Describes one parameter in a function's call signature.
///
/// A "slot template" — the type-level version of a `Slot` without
/// a concrete value. Parameters are listed in positional order
/// matching the DSL syntax.
///
/// A parameter is built with [`ParamSpec::new`] or [`ParamSpec::wire`]
/// and the `with_` methods, all `const`, so a signature can live in a
/// `static`. The struct is `#[non_exhaustive]`: a field added later is
/// not a breaking change to a host that builds one.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ParamSpec {
    /// Parameter name (for error messages and describe output).
    pub name: &'static str,
    /// Wire or constant, and if constant, what type.
    pub slot_type: SlotType,
    /// Whether this parameter must be provided.
    pub required: bool,
    /// Example value for this parameter, as program text, used for
    /// probing compile level and for documentation. Wire params use
    /// `"cycle"`; a const param with a declared default uses that
    /// default, which passes validation; a const param without one is
    /// empty, since the signature offers no value to show.
    pub example: &'static str,
    /// Optional assembly-time validation rule. The factory enforces this before
    /// `build_node` so node constructors can stay infallible and
    /// branch-free at runtime. `None` = no constraint declared
    /// (default for wires and unconstrained constants).
    pub constraint: Option<crate::dsl::const_constraints::ConstConstraint>,
    /// For a constant parameter, whether it may take a value fixed only
    /// when the kernel is initialized (polydat_grammar.md §8):
    /// [`ConstKind::State`], the default, or [`ConstKind::Build`], a
    /// value the program's code is made from, which a late value is
    /// refused for when the program is built.
    pub const_kind: ConstKind,
    /// For a wire parameter a call may leave out, the value it takes
    /// then, as program text (`[]`, `0`): the call compiles it in the
    /// wire's place, as if it had written it, so the node always has
    /// the wire. `None` for a required wire and for every constant,
    /// whose default is its [`Self::example`].
    pub wire_default: Option<&'static str>,
    /// For a constant parameter that also takes a function
    /// (module_system.md §8), the function type it takes, as program
    /// text (`fn(vec_f64) -> f64`): a call passes a module or a library
    /// node by name, a partial application, or a function parameter of
    /// an enclosing module there, which the compiler compiles with the
    /// program and hands the node as a
    /// [`NodeFunction`](crate::derive_support::NodeFunction). `None` for
    /// every other parameter.
    pub function: Option<&'static str>,
}

/// What a constant parameter takes (polydat_grammar.md §8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConstKind {
    /// A value the node reads, and derives state from (a polynomial, a
    /// lookup table, round keys, a bound): known when the program is
    /// built, it is an immediate the build folds and lowers by; fixed
    /// only when the kernel is initialized, the node's state is derived
    /// from it then, per kernel, in one program for every value. The
    /// default.
    #[default]
    State,
    /// A value the program's code is made from, which has to be known
    /// when the program is built; the text says why ("the template's
    /// text", "a strategy name"). A value fixed only at initialization
    /// is refused, saying so.
    Build(&'static str),
}

impl ParamSpec {
    /// A required parameter `name` of the slot type `slot_type`, with no
    /// constraint. Its example is `cycle` for a wire, which every
    /// program can pass, and empty for a constant, which has none to
    /// offer until [`Self::with_example`] gives one.
    pub const fn new(name: &'static str, slot_type: SlotType) -> Self {
        Self {
            name,
            slot_type,
            required: true,
            example: if matches!(slot_type, SlotType::Wire) {
                "cycle"
            } else {
                ""
            },
            constraint: None,
            const_kind: ConstKind::State,
            wire_default: None,
            function: None,
        }
    }

    /// A required wire parameter `name`.
    pub const fn wire(name: &'static str) -> Self {
        Self::new(name, SlotType::Wire)
    }

    /// The wire parameter, but one a call may leave out, taking
    /// `default`, program text such as `[]`, in its place
    /// ([`Self::wire_default`]).
    pub const fn with_wire_default(mut self, default: &'static str) -> Self {
        self.required = false;
        self.wire_default = Some(default);
        self
    }

    /// The parameter, but one a call may leave out: a constant with a
    /// default, or a variadic tail that may be empty.
    pub const fn optional(mut self) -> Self {
        self.required = false;
        self
    }

    /// The parameter with `example` as its example value, written as
    /// program text.
    pub const fn with_example(mut self, example: &'static str) -> Self {
        self.example = example;
        self
    }

    /// The constant parameter as one whose value has to be known when
    /// the program is built ([`ConstKind::Build`]), for the reason
    /// `why`.
    pub const fn build_only(mut self, why: &'static str) -> Self {
        self.const_kind = ConstKind::Build(why);
        self
    }

    /// The constant parameter as one that also takes a function of the
    /// type `ty`, written as program text (`fn(vec_f64) -> f64`)
    /// ([`Self::function`]).
    pub const fn takes_function(mut self, ty: &'static str) -> Self {
        self.function = Some(ty);
        self
    }

    /// The parameter with the constraint `c`, which the factory checks
    /// before it builds the node.
    pub const fn with_constraint(
        mut self,
        c: crate::dsl::const_constraints::ConstConstraint,
    ) -> Self {
        self.constraint = Some(c);
        self
    }
}

/// Arity specification for a function signature.
///
/// Describes which parts of the parameter list are fixed vs repeatable.
#[derive(Debug, Clone, Default)]
pub enum Arity {
    /// Exactly the parameters declared in `params`.
    #[default]
    Fixed,
    /// Trailing wire parameters repeat (sum, product, min, max).
    VariadicWires {
        /// The fewest trailing wires allowed.
        min_wires: usize,
    },
    /// Trailing constant parameters repeat (mixed_radix).
    VariadicConsts {
        /// The fewest trailing constants allowed.
        min_consts: usize,
    },
    /// A repeating group of slot types (weighted_sum).
    VariadicGroup {
        /// The slot types of one repetition, in order.
        group: &'static [SlotType],
        /// The fewest repetitions allowed.
        min_repeats: usize,
    },
}

/// Output-type contract for a registered function.
///
/// Most nodes have fixed port types declared by their constructor's
/// `NodeMeta`. Some — `log_info`, `identity`, anything documented
/// as "pass-through" — produce an output whose type matches one
/// of their inputs. Declaring this here makes the contract visible
/// to the assembler, the build-node dispatch path, registry
/// listings, and any future static analysis, instead of being
/// buried inside an `eval` that silently passes values through a
/// wire whose declared type lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputType {
    /// Output types are whatever the constructor's `NodeMeta`
    /// declares — independent of input wire types. The default;
    /// covers the vast majority of nodes (`hash`, `regex_match`,
    /// `mod`, …) whose I/O contract is type-fixed.
    Fixed,
    /// The function's single output port has the same type as the
    /// argument that fills the parameter at the given index of
    /// [`FuncSig::params`]. The DSL's type inference reads that
    /// argument's type for the call's, so `default_or(x, 0.0) * k`
    /// over an `f64` `x` is an `f64` product. The build dispatch resolves
    /// the wire's type from the assembler and the module's
    /// `build_node` reads it from the supplied `wire_types` slice
    /// to construct a port-typed node. Used by pass-through
    /// nodes (`log_info`, `log_debug`, …).
    SameAsInput(usize),
}

/// Description of a registered function's signature.
///
/// A signature is built with [`FuncSig::new`] and the `with_` methods,
/// all `const`, so a module's signatures can live in a `static`:
///
/// ```
/// use polydat_core::ast::{PortType, SlotType};
/// use polydat_core::dsl::registry::{FuncCategory, FuncSig, ParamSpec};
///
/// static SIGS: &[FuncSig] = &[FuncSig::new(
///     "counted_mod",
///     FuncCategory::Arithmetic,
///     &[ParamSpec::wire("x"), ParamSpec::new("m", SlotType::ConstU64).with_example("7")],
/// )
/// .with_description("mod, built by a host factory")
/// .with_output_port(PortType::U64)];
/// # assert_eq!(SIGS[0].outputs, 1);
/// ```
///
/// The struct is `#[non_exhaustive]`: a field added later is not a
/// breaking change to a host that builds one, since the new field
/// arrives with its default.
#[non_exhaustive]
pub struct FuncSig {
    /// Function name as used in the DSL.
    pub name: &'static str,
    /// Functional category.
    pub category: FuncCategory,
    /// Number of output ports (0 = dynamic, determined at compile time).
    pub outputs: usize,
    /// Short description for help/error messages.
    pub description: &'static str,
    /// Detailed help text: theory, usage examples, parameter meanings.
    /// Long-form help text for listings and documentation.
    pub help: &'static str,
    /// For variadic functions: the identity element for zero inputs.
    pub identity: Option<u64>,
    /// Factory for variadic nodes: takes wire count, returns node.
    pub variadic_ctor: Option<fn(usize) -> Box<dyn crate::ast::PolydatNode>>,
    /// Positional parameter list: wires and constants in call order.
    pub params: &'static [ParamSpec],
    /// Arity specification.
    pub arity: Arity,
    /// Input commutativity for this function.
    pub commutativity: crate::ast::Commutativity,
    /// Optional resolver hint for `Handle`-typed input ports. When
    /// the binding compiler emits this function and a `Handle`
    /// input is wired to a `Str`-producing source, it splices in
    /// the named resolver to convert the string into a handle. This
    /// is the "string-conversion node insertion" mechanism of
    /// source-string call-site sugar. `None` means no
    /// auto-promotion — the caller must pass a `Handle` directly.
    pub default_resolver: Option<DefaultResolver>,
    /// Output-type contract — `Fixed` for the vast majority of
    /// nodes; `SameAsInput(idx)` for type-polymorphic pass-throughs
    /// (e.g. `log_info` whose output type tracks its sole input).
    pub output_type: OutputType,
    /// Concrete port type of the single output, when statically
    /// known (`#[polydat_node]` emits it from the return type's
    /// `Wire::PORT`). `None` for tuple/dynamic/polymorphic outputs
    /// and for hand registrations that don't declare one. The DSL
    /// type inference (`binding::infer_expr_type`) reads this
    /// FIRST — the name-prefix heuristic is only the fallback —
    /// so call-expression operand typing flows from the symbol
    /// registry, not from a hand-maintained list.
    pub output_port: Option<crate::ast::PortType>,
    /// The named, typed outputs of a node with several, in order: its
    /// record type (type_system.md §8), `stability`'s
    /// `[("level", F64), ("stable", Bool)]`. Empty for a node with one
    /// output, or whose outputs are counted when it is built. The
    /// compiler reads a call's members from here before it builds the
    /// node, so `stability(xs).level < 1.0` is typed as the `f64` it is.
    pub output_members: &'static [(&'static str, crate::ast::PortType)],
}

/// Auto-resolver kind attached to handle-taking functions. Tells the
/// binding compiler which resolver to splice in when a string source
/// is wired to a handle input port.
#[derive(Debug, Clone, Copy)]
pub enum DefaultResolver {
    /// Insert `dataset_open(<source_wire>, "<facet>")` between the
    /// string source and the handle input.
    Facet(&'static str),
    /// Insert `dataset_group_open(<source_wire>)` between the string
    /// source and the handle input.
    Group,
}

impl FuncSig {
    /// The signature of `name` in `category` taking `params`: one
    /// output of a fixed type not stated here, a fixed arity, positional
    /// inputs, no description or help, and none of the optional parts.
    /// The `with_` methods change each of these.
    pub const fn new(
        name: &'static str,
        category: FuncCategory,
        params: &'static [ParamSpec],
    ) -> Self {
        Self {
            name,
            category,
            outputs: 1,
            description: "",
            help: "",
            identity: None,
            variadic_ctor: None,
            params,
            arity: Arity::Fixed,
            commutativity: crate::ast::Commutativity::Positional,
            default_resolver: None,
            output_type: OutputType::Fixed,
            output_port: None,
            output_members: &[],
        }
    }

    /// The signature with `outputs` output ports (0 for a count fixed at
    /// compile time).
    pub const fn with_outputs(mut self, outputs: usize) -> Self {
        self.outputs = outputs;
        self
    }

    /// The signature with the short description `description`.
    pub const fn with_description(mut self, description: &'static str) -> Self {
        self.description = description;
        self
    }

    /// The signature with the long-form help text `help`.
    pub const fn with_help(mut self, help: &'static str) -> Self {
        self.help = help;
        self
    }

    /// The signature of a variadic function whose identity element, for
    /// zero inputs, is `identity`.
    pub const fn with_identity(mut self, identity: u64) -> Self {
        self.identity = Some(identity);
        self
    }

    /// The signature of a variadic function whose node for a given
    /// wire count `ctor` builds.
    pub const fn with_variadic_ctor(
        mut self,
        ctor: fn(usize) -> Box<dyn crate::ast::PolydatNode>,
    ) -> Self {
        self.variadic_ctor = Some(ctor);
        self
    }

    /// The signature with the arity `arity`.
    pub const fn with_arity(mut self, arity: Arity) -> Self {
        self.arity = arity;
        self
    }

    /// The signature with the input commutativity `commutativity`.
    pub const fn with_commutativity(mut self, commutativity: crate::ast::Commutativity) -> Self {
        // `Commutativity::Groups` owns a `Vec`, so a `const fn` cannot
        // drop the value it replaces and forgets it instead. A static
        // signature cannot hold a `Groups` (no `Vec` is built in a
        // `const` context), so what is forgotten there owns nothing;
        // a runtime caller replacing a `Groups` leaks its lists.
        let replaced = std::mem::replace(&mut self.commutativity, commutativity);
        std::mem::forget(replaced);
        self
    }

    /// The signature whose `Handle` inputs, wired from a `Str`, are
    /// resolved by `resolver`.
    pub const fn with_default_resolver(mut self, resolver: DefaultResolver) -> Self {
        self.default_resolver = Some(resolver);
        self
    }

    /// The signature with the output-type contract `output_type`.
    pub const fn with_output_type(mut self, output_type: OutputType) -> Self {
        self.output_type = output_type;
        self
    }

    /// The signature whose single output has the port type `port`.
    pub const fn with_output_port(mut self, port: crate::ast::PortType) -> Self {
        self.output_port = Some(port);
        self
    }

    /// The signature whose outputs are the named, typed `members`, in
    /// order: a node with several outputs, whose call is a record of
    /// them (type_system.md §8). Sets the output count to theirs.
    pub const fn with_output_members(
        mut self,
        members: &'static [(&'static str, crate::ast::PortType)],
    ) -> Self {
        self.outputs = members.len();
        self.output_members = members;
        self
    }

    /// Number of wire inputs in the fixed parameter list.
    pub fn wire_input_count(&self) -> usize {
        self.params.iter().filter(|p| p.slot_type.is_wire()).count()
    }

    /// Whether this function accepts variadic arguments.
    pub fn is_variadic(&self) -> bool {
        !matches!(self.arity, Arity::Fixed)
    }

    /// Constant parameter names and whether they're required.
    pub fn const_param_info(&self) -> Vec<(&'static str, bool)> {
        self.params
            .iter()
            .filter(|p| p.slot_type.is_const())
            .map(|p| (p.name, p.required))
            .collect()
    }
}

impl std::fmt::Debug for FuncSig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FuncSig")
            .field("name", &self.name)
            .field("category", &self.category)
            .field("params", &self.params)
            .field("arity", &self.arity)
            .finish()
    }
}

impl Clone for FuncSig {
    fn clone(&self) -> Self {
        Self {
            name: self.name,
            category: self.category,
            outputs: self.outputs,
            description: self.description,
            help: self.help,
            identity: self.identity,
            variadic_ctor: self.variadic_ctor,
            params: self.params,
            arity: self.arity.clone(),
            commutativity: self.commutativity.clone(),
            default_resolver: self.default_resolver,
            output_type: self.output_type,
            output_port: self.output_port,
            output_members: self.output_members,
        }
    }
}

/// The refusal of a node named as a predicate whose outputs break the
/// rule (library_catalog.md, "Predicate names"): a node whose name
/// begins with `is_`, `has_` or `can_` answers exactly one output, of
/// type `bool`, so its call is a `bool` wherever one is written. `None`
/// for a node that keeps the rule, or whose name is no predicate's.
pub fn predicate_refusal(name: &str, outputs: &[crate::ast::PortType]) -> Option<String> {
    let prefix = ["is_", "has_", "can_"]
        .into_iter()
        .find(|p| name.starts_with(p))?;
    if matches!(outputs, [crate::ast::PortType::Bool]) {
        return None;
    }
    let shown = outputs
        .iter()
        .map(|t| t.to_keyword())
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "`{name}` is named as a predicate (`{prefix}…`), so it answers exactly one \
         bool, and its registration answers ({shown}); a node whose answer is \
         structured or not a bool takes a name without `{prefix}`"
    ))
}

/// Return the full registry of known functions: the signatures of every
/// linked factory ([`factories`]).
pub fn registry() -> Vec<FuncSig> {
    let mut funcs = Vec::new();
    for factory in factories() {
        funcs.extend_from_slice(factory.signatures());
    }
    funcs
}

/// Return functions grouped by category in display order.
pub fn by_category() -> Vec<(FuncCategory, Vec<FuncSig>)> {
    let reg = registry();
    let mut groups: std::collections::HashMap<FuncCategory, Vec<FuncSig>> =
        std::collections::HashMap::new();
    for sig in reg {
        groups.entry(sig.category).or_default().push(sig);
    }
    FuncCategory::display_order()
        .iter()
        .filter_map(|cat| groups.remove(cat).map(|funcs| (*cat, funcs)))
        .collect()
}

/// Find the closest function name to a misspelling, among the
/// registered functions and the [`Overload`] names. A function whose
/// name begins `__`, the catalog's adapters (`__f64_to_i64`), is the
/// compiler's and is never suggested.
///
/// Among names equally close, the one first in name order is answered,
/// so the suggestion is the same on every platform: the registry's own
/// order is the order its entries were linked in, which differs from
/// one target to the next.
pub fn suggest_function(name: &str) -> Option<&'static str> {
    let reg = registry();
    let names = reg
        .iter()
        .map(|sig| sig.name)
        .chain(overloads().map(|o| o.name))
        .filter(|candidate| !candidate.starts_with("__"));
    let mut best: Option<(&str, usize)> = None;
    for candidate in names {
        let dist = edit_distance(name, candidate);
        if dist <= 3 && best.is_none_or(|(held, least)| (dist, candidate) < (least, held)) {
            best = Some((candidate, dist));
        }
    }
    best.map(|(name, _)| name)
}

/// The signature of what a program calls by `name`: the registered
/// function `name`, or, for an [`Overload`] such as `vec_dot`, its
/// first form's ([`Overload::signature`]), whose parameters every form
/// shares. `None` means no call to `name` can build. For an overload
/// the signature's `name` is the form's, such as `vec_dot_f32`;
/// [`resolve_call`] names the form a call with given wire types builds,
/// and [`lookup_registered`] answers only for registered functions.
/// Every factory is `'static`, so its signatures are too, and no
/// allocation is needed.
pub fn lookup(name: &str) -> Option<&'static FuncSig> {
    lookup_registered(name).or_else(|| overload(name).and_then(Overload::signature))
}

/// Find a registered function by its exact name: the signature of the
/// factory that builds it. Unlike [`lookup`], it answers `None` for an
/// overloaded name, which no factory builds itself.
pub fn lookup_registered(name: &str) -> Option<&'static FuncSig> {
    factories().find_map(|factory| factory.signatures().iter().find(|sig| sig.name == name))
}

/// The edit distance between `a` and `b`, in characters: the fewest
/// insertions, deletions, substitutions and swaps of two adjacent
/// characters that make one the other (the optimal string alignment
/// distance), so a transposed pair, `sede` for `seed`, is one edit. What
/// [`suggest_function`] and a refused name's suggestion
/// (`iteration::comprehension::suggest_nearest`) rank by.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut matrix = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in matrix[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            let mut best = (matrix[i - 1][j] + 1)
                .min(matrix[i][j - 1] + 1)
                .min(matrix[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(matrix[i - 2][j - 2] + 1);
            }
            matrix[i][j] = best;
        }
    }
    matrix[a.len()][b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A swap of two adjacent characters is one edit, as an insertion, a
    /// deletion and a substitution are.
    #[test]
    fn edit_distance_counts_a_transposition_as_one_edit() {
        assert_eq!(edit_distance("sede", "seed"), 1);
        assert_eq!(edit_distance("cycel", "cycle"), 1);
        assert_eq!(edit_distance("seed", "seed"), 0);
        assert_eq!(edit_distance("seed", "sed"), 1);
        assert_eq!(edit_distance("seed", "send"), 1);
        assert_eq!(edit_distance("abcd", "badc"), 2);
        assert_eq!(edit_distance("", "abc"), 3);
    }

    #[test]
    fn suggest_no_match() {
        assert_eq!(suggest_function("zzzzzzzzz"), None);
    }

    #[test]
    fn lookup_missing() {
        assert!(lookup("nonexistent").is_none());
    }

    #[test]
    fn every_function_has_category() {
        let reg = registry();
        for sig in &reg {
            // Just verify the category display name is non-empty
            assert!(
                !sig.category.display_name().is_empty(),
                "function '{}' has no category display name",
                sig.name
            );
        }
    }

    #[test]
    fn lookup_answers_for_an_overloaded_name_and_lookup_registered_does_not() {
        for o in overloads().filter(|o| lookup_registered(o.forms[0].func).is_some()) {
            let sig = lookup(o.name).unwrap_or_else(|| panic!("{} is not callable", o.name));
            assert_eq!(sig.name, o.forms[0].func, "{}", o.name);
            assert!(lookup_registered(o.name).is_none(), "{}", o.name);
        }
    }

    #[test]
    fn overloads_by_category_lists_every_overload_once() {
        let listed: usize = overloads_by_category().iter().map(|(_, o)| o.len()).sum();
        assert_eq!(listed, overloads().count());
    }

    // An overload whose first form is not registered, as a host's
    // misspelled registration would be.
    inventory::submit! {
        Overload::new(
            "registry_test_misspelled_overload",
            &[OverloadForm::new(
                &[crate::ast::PortType::U64],
                "registry_test_no_such_function",
            )],
        )
    }

    #[test]
    fn an_overload_of_no_registered_function_is_uncategorised_and_uncallable() {
        let name = "registry_test_misspelled_overload";
        let unlisted: Vec<_> = unlisted_overloads().iter().map(|o| o.name).collect();
        assert_eq!(unlisted, [name]);
        assert!(lookup(name).is_none());
        let (category, names) = overloads_by_category()
            .pop()
            .expect("the misspelled overload is listed");
        assert_eq!(category, FuncCategory::Uncategorised);
        assert_eq!(names.iter().map(|o| o.name).collect::<Vec<_>>(), [name]);
    }

    #[test]
    fn no_registered_function_is_uncategorised() {
        assert!(
            registry()
                .iter()
                .all(|sig| sig.category != FuncCategory::Uncategorised)
        );
    }

    #[test]
    fn by_category_covers_all() {
        let grouped = by_category();
        let total: usize = grouped.iter().map(|(_, funcs)| funcs.len()).sum();
        let reg = registry();
        assert_eq!(
            total,
            reg.len(),
            "by_category must cover all registered functions"
        );
    }

    #[test]
    fn category_parse_roundtrip() {
        for cat in FuncCategory::display_order() {
            let name = cat.display_name();
            let parsed = FuncCategory::parse(name);
            assert_eq!(parsed, Some(*cat), "failed to parse category '{name}'");
        }
    }

    #[test]
    fn registry_has_entries() {
        let reg = registry();
        assert!(reg.len() > 50, "registry should have 50+ functions");
    }

    // --- Unified param model tests ---

    #[test]
    fn printf_has_const_str_param() {
        // printf is a `#[polydat_node]` with a `Const<&str> format`
        // arg + `&[Value] parts` variadic. The macro lists both in
        // `params` (the variadic arg appears as a SlotType::Wire
        // entry whose count is governed by the node's
        // `Arity::VariadicWires`). The load-bearing assertion is that
        // the FIRST param is the format ConstStr and the arity is
        // variadic.
        let sig = lookup("printf").unwrap();
        assert!(
            !sig.params.is_empty(),
            "printf must have at least the format param"
        );
        assert!(matches!(sig.params[0].slot_type, SlotType::ConstStr));
        assert!(matches!(sig.arity, Arity::VariadicWires { .. }));
    }
}

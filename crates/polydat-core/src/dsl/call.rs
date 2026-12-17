// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering a call of a library node or a module (polydat_grammar.md
//! §8): the arguments matched to the parameters, each filling its
//! parameter by the rule of its kind, and identical pure calls of a
//! scope shared as one node (type_system.md §8.6).

use crate::ast::{PortType, SlotType};
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::*;
use crate::dsl::factory::{ConstArg, build_node};
use crate::dsl::lexer::Span;
use crate::dsl::registry;
use crate::library::identity::Identity;

use super::binding::{expr_span, infer_expr_type, is_const_literal};
use super::compile::Compiler;
use super::family::is_unsigned_word;
use super::literal::{ListLiteral, SlotLiteral, StartRefusal};
use super::records::{MemberValue, RecordType, RecordValue, ScalarRole, Shape};

/// A wire argument whose wire is built once the node it reaches is
/// built, and its port's type known: a literal, which takes that type
/// when it is a value of it, and a list literal.
enum PendingArg<'e> {
    /// A literal, negated where it is written `-n`, at `span`.
    Literal {
        literal: SlotLiteral<'e>,
        negated: bool,
        span: Span,
    },
    /// A list literal written at `span`.
    List { list: ListLiteral<'e>, span: Span },
}

impl PendingArg<'_> {
    /// The argument as a call's key holds it: its text, as written.
    fn key_text(&self) -> String {
        match self {
            PendingArg::Literal {
                literal, negated, ..
            } => format!("{}{}", if *negated { "-" } else { "" }, literal.shown()),
            PendingArg::List { list, .. } => format!("{:?}", list.elements()),
        }
    }
}

/// A call placed in the assembler ([`Compiler::place_call`]): the node
/// that answers it and that node's outputs.
struct PlacedCall {
    /// The node's name.
    node: String,
    /// The node's outputs, by name and type, in order.
    outs: Vec<(String, PortType)>,
    /// Whether the node is an earlier identical call's, shared.
    shared: bool,
}

impl PlacedCall {
    /// The record a node with several outputs answers: each member its
    /// output port of that position (type_system.md §8).
    fn record(&self) -> RecordValue {
        RecordValue {
            ty: RecordType::new(
                self.outs
                    .iter()
                    .map(|(n, t)| (n.clone(), Shape::Value(*t)))
                    .collect(),
            ),
            members: (0..self.outs.len())
                .map(|i| MemberValue::Wire(WireRef::node_port(&self.node, i)))
                .collect(),
        }
    }
}

/// The canonical form of a call of a pure node (type_system.md §8.6):
/// the function and every argument, a wire by its resolved reference, a
/// literal by its type and text, and a constant by its kind and bits,
/// defaults filled. Two calls with one key build one node in a scope.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CallKey {
    func: String,
    args: Vec<String>,
}

/// A constant argument as a call's key holds it: its kind and its bits,
/// so `0.0` and `-0.0` are two constants and a NaN is equal to itself.
/// A value the compiler built is keyed by its identity, so no two are
/// taken for one.
fn const_key(c: &ConstArg) -> String {
    match c {
        ConstArg::Int(v) => format!("int:{v}"),
        ConstArg::Float(x) => format!("float:{:016x}", x.to_bits()),
        ConstArg::Str(s) => format!("str:{}:{s}", s.len()),
        ConstArg::Bool(b) => format!("bool:{b}"),
        ConstArg::List(items) => format!(
            "list:[{}]",
            items.iter().map(const_key).collect::<Vec<_>>().join(",")
        ),
        ConstArg::Opaque(value) => format!("opaque:{:p}", std::sync::Arc::as_ptr(value)),
    }
}

/// What the program wrote for the node of `call` bound to `targets`, as a
/// refusal of one of its inputs names it: the targets, `'p'
/// (stability_profile)` or `'a, b' (f)`, where each is a name the program
/// wrote, and otherwise, for a call nested in an expression, written in a
/// module's body or answering a record within an expression, the call at
/// its position, `` `stability_profile(…)` at line 2, col 6 ``
/// ([`Compiler::written_at`]).
fn call_label(compiler: &Compiler, call: &CallExpr, targets: &[String]) -> String {
    if !targets.is_empty() && targets.iter().all(|t| is_written(t)) {
        format!("'{}' ({})", targets.join(", "), call.func)
    } else {
        compiler.written_at(&format!("{}(…)", call.func), call.span)
    }
}

/// Whether `name` is one the program wrote, not one the compiler made
/// up for a value nested in an expression (`r__anon_0`), for a module
/// body's binding (`__m_0_o`) or for another internal node
/// (`__destruct_3`).
pub(super) fn is_written(name: &str) -> bool {
    crate::kernel::is_written_name(name)
}

/// How a refusal names a node the compiler placed for a part of an
/// expression, `shown` as written at `span`: `` `hash(…)` at line 2,
/// col 6 ``.
pub(super) fn expr_label(shown: &str, span: Span) -> String {
    format!("`{shown}` at {}", span)
}

impl Compiler {
    /// How a refusal or a run-time failure names a part of an
    /// expression, `shown` as written at `span` ([`expr_label`]). A
    /// position in a module file names the file, and the program's call
    /// of the module whose body is inlining is named too
    /// (`Compiler::try_inline_module`): `` `f64_div(…)` at
    /// reducers.polydat line 120, col 5, in `mean_of` called at line 2,
    /// col 6 ``. A part the caller wrote, which the inlining substituted
    /// into the body, is at its position in the program. A name the
    /// inlining gives a body's binding or function parameter is shown
    /// as the body writes it ([`Compiler::as_written`]).
    pub(super) fn written_at(&self, shown: &str, span: Span) -> String {
        let shown = &self.as_written(shown);
        match (span.origin, &self.inlined_call) {
            (Some(_), Some(call)) => format!("{}, in {call}", expr_label(shown, span)),
            _ => expr_label(shown, span),
        }
    }

    /// Lower a call of a library node or a module, `call`, to the node
    /// it builds, bound to `targets` (polydat_grammar.md §8).
    ///
    /// A module the program defines, and a name no library node has,
    /// is a module ([`Self::try_inline_module`]). A library call is its
    /// node, built or shared ([`Self::place_call`]): a node with one
    /// output is the one target's value; a node with several answers a
    /// record of them (type_system.md §8), which one target binds and
    /// several destructure by position. A call binds no more targets
    /// than its node has outputs.
    pub(super) fn compile_call(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
    ) -> Result<(), String> {
        // A call of a function parameter is a call of its function
        // (module_system.md §8).
        if self.is_function(&call.func) {
            return self.compile_function_call(asm, targets, call);
        }
        // A stream's count, ended flag or open segment
        // (carried_folds.md §3.2).
        if let Some(lowered) = self.compile_stream_intrinsic(asm, targets, call) {
            return lowered;
        }
        // A fold over a comprehension (comprehension_forms.md §9.5.5).
        if self.is_fold(call) {
            return self.compile_fold(asm, targets, call);
        }
        let found = registry::lookup(&call.func);
        let Some(sig) = found.filter(|_| !self.has_known_module(&call.func)) else {
            if self.try_inline_module(asm, &call.func, &call.args, targets, call.span)? {
                return Ok(());
            }
            // Neither: the registry's refusal names it, with a
            // suggestion.
            return Err(
                match build_node(&self.build_context(), &call.func, &[], &[], &[]) {
                    Err(e) => e,
                    Ok(_) => format!("unknown function: '{}'", call.func),
                },
            );
        };
        let placed = self.place_call(asm, sig, call, targets)?;
        if targets.len() > placed.outs.len() {
            let names = placed
                .outs
                .iter()
                .map(|(name, _)| format!("`{name}`"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "{}: `{}` has {} output{} ({names}), and {} targets bind it",
                call.span,
                call.func,
                placed.outs.len(),
                if placed.outs.len() == 1 { "" } else { "s" },
                targets.len()
            ));
        }
        if placed.outs.len() > 1 {
            // Each member is a node of its output port's own type, so a
            // heterogeneous record (`stability`'s `{level: f64, stable:
            // bool}`) resolves.
            let value = placed.record();
            if let [target] = targets {
                return self.bind_record(asm, target, &value);
            }
            return self.destructure_record(asm, targets, &value, &call.func, call.span);
        }
        // One output. A call that shares an identical earlier one is a
        // node of its own name reading that one's.
        if placed.shared {
            let ty = placed.outs.first().map_or(PortType::U64, |(_, t)| *t);
            asm.add_node(
                &targets[0],
                Box::new(Identity::new(ty)),
                vec![WireRef::node(&placed.node)],
            );
            self.all_names.push(targets[0].clone());
        }
        Ok(())
    }

    /// The record a call of the library node `call` answers, its node
    /// built or shared ([`Self::place_call`]): each member the node's
    /// output port of its position (type_system.md §8). Refused, naming
    /// the call, when the node has one output.
    pub(super) fn call_record(
        &mut self,
        asm: &mut PolydatAssembler,
        call: &CallExpr,
    ) -> Result<RecordValue, String> {
        let sig = registry::lookup(&call.func)
            .ok_or_else(|| format!("unknown function: '{}'", call.func))?;
        let placed = self.place_call(asm, sig, call, &[])?;
        if placed.outs.len() < 2 {
            return Err(format!(
                "{}: `{}` answers one value, not a record (type_system.md §8)",
                call.span,
                super::pprint::pp_expr(&Expr::Call(call.clone()))
            ));
        }
        Ok(placed.record())
    }

    /// Lower a call of the library node `sig` to its node, and place it
    /// (polydat_grammar.md §8). The node of a call with one output bound
    /// to one of `targets` is named by it; any other is named internally.
    /// The node is labelled with what the program wrote
    /// ([`PolydatAssembler::label_call`]): the targets, where the program
    /// named them, or else the call at its position, so a refusal of one
    /// of its inputs never names a node the compiler made up.
    ///
    /// A call of a pure node is shared within the scope (type_system.md
    /// §8.6): a call with the same function, the same arguments matched
    /// to its parameters with every default filled, the same constants
    /// (by kind and bits) and the same resolved wires as an earlier one
    /// is that call's node, and builds none. A node that is not
    /// [`Purity::Pure`](crate::ast::Purity::Pure), and any call written
    /// in a `const`, `shared` or `volatile` binding, is never shared, so
    /// two `counter()` calls stay two counters. Arguments are not
    /// reordered: `f(a, b)` and `f(b, a)` are two calls.
    ///
    /// The arguments are matched to the parameters by position and by
    /// name ([`super::call_args::match_args`]); then each fills its
    /// parameter:
    ///
    /// - a constant parameter takes a literal, or an expression whose
    ///   value is known when the program is built
    ///   ([`Self::known_constant`]); a list parameter takes a list
    ///   literal's elements;
    /// - a wire parameter takes a wire. A literal there is a constant
    ///   the build folds, of the type of the port it reaches when it is
    ///   a value of that type, and of its own type otherwise
    ///   ([`super::literal`]); a number outside the port's range is
    ///   refused. A list literal is a constant list, of the port's list
    ///   type where the port has one. A record is refused there, naming
    ///   it and its members (type_system.md §8). A wire the call leaves
    ///   out takes its declared default
    ///   ([`ParamSpec::wire_default`](registry::ParamSpec::wire_default)),
    ///   compiled as if the call had written it.
    /// - the condition of a selection (`select`, `select_u64`, …) is
    ///   read for its truth when it is not an unsigned integer or a
    ///   `bool` ([`Self::compile_truth`]).
    fn place_call(
        &mut self,
        asm: &mut PolydatAssembler,
        sig: &'static registry::FuncSig,
        call: &CallExpr,
        targets: &[String],
    ) -> Result<PlacedCall, String> {
        self.refuse_hole_call(call)?;
        let single = (targets.len() == 1).then(|| targets[0].as_str());
        let params = call_params(sig);
        let matched = match_call(sig, call, &params)?;
        let slot_of = |i: usize| slot_at(sig, i);
        let param_name = |i: usize| -> String {
            sig.params
                .get(i)
                .or(sig.params.last())
                .map_or_else(|| format!("argument {}", i + 1), |p| p.name.to_string())
        };
        let conditioned = registry::overload(&call.func).is_some_and(|o| o.conditioned());
        let parse_default = |name: &str, text: &str| {
            super::lexer::lex(text)
                .and_then(super::parser::parse_expression)
                .map_err(|e| {
                    format!(
                        "`{}`: the default of `{name}`, {text}, does not read as a value: {e}",
                        call.func
                    )
                })
        };
        // A constant the call leaves out before one it gives takes its
        // default, compiled as if the call had written it, so every
        // later constant keeps its position. A wire the call leaves out
        // takes its default wherever it is, since the node has the wire.
        let last_given = matched.iter().rposition(Option::is_some);
        let defaults: Vec<Option<Expr>> = params
            .iter()
            .enumerate()
            .map(|(i, p)| match (matched.get(i), p.default) {
                (Some(None), Some(text))
                    if last_given.is_some_and(|last| last > i)
                        || sig.params[i].slot_type.is_wire() =>
                {
                    parse_default(p.name, text).map(Some)
                }
                _ => Ok(None),
            })
            .collect::<Result<_, String>>()?;

        let mut wire_refs: Vec<WireRef> = Vec::new();
        let mut wire_types: Vec<PortType> = Vec::new();
        let mut pending: Vec<(usize, PendingArg<'_>)> = Vec::new();
        let mut const_args: Vec<ConstArg> = Vec::new();
        // The constants fixed only when the kernel is initialized
        // (polydat_grammar.md §8), by their index in `const_args`.
        let mut late: Vec<super::late::LateConst> = Vec::new();

        for (i, arg) in matched.iter().enumerate() {
            let Some(expr) = arg.or_else(|| defaults.get(i).and_then(Option::as_ref)) else {
                // Left out with no parameter given after it: its node
                // takes its default.
                continue;
            };
            let slot = slot_of(i);
            let at = match expr_span(expr) {
                Span { line: 0, .. } => call.span,
                s => s,
            };
            if slot.is_const() {
                // A list parameter, or the repeating last constant of a
                // variadic signature, takes a list's elements.
                let takes_list = matches!(
                    slot,
                    SlotType::ConstVec | SlotType::ConstVecU64 | SlotType::ConstVecF64
                ) || (matches!(sig.arity, registry::Arity::VariadicConsts { .. })
                    && i + 1 >= sig.params.len());
                // A value fixed only when the kernel is initialized: a
                // state parameter takes it in each kernel's state slot,
                // a build-only one refuses it (polydat_grammar.md §8).
                let declared = sig.params.get(i).or(sig.params.last());
                let example = sig.params.get(i).map_or("", |p| p.example);
                let kind =
                    declared.map_or(crate::dsl::registry::ConstKind::State, |p| p.const_kind);
                // A parameter that takes a function, given one: the
                // function, compiled with the program
                // (module_system.md §8).
                if let Some(fn_type) = sig.params.get(i).and_then(|p| p.function)
                    && let Some(constant) = self.node_function_argument(
                        asm,
                        &call.func,
                        &param_name(i),
                        fn_type,
                        expr,
                        at,
                    )?
                {
                    const_args.push(constant);
                    continue;
                }
                if let Some((constants, taken)) = self.late_constant(
                    asm,
                    &call.func,
                    &param_name(i),
                    slot,
                    takes_list,
                    kind,
                    example,
                    expr,
                    at,
                    const_args.len(),
                )? {
                    const_args.extend(constants);
                    late.push(taken);
                    continue;
                }
                self.const_argument(
                    &call.func,
                    &param_name(i),
                    slot,
                    takes_list,
                    expr,
                    at,
                    &mut const_args,
                )?;
                continue;
            }
            match expr {
                Expr::For(source) => {
                    return Err(format!(
                        "{}: `for {}`: a `for` producer compiles only as the whole \
                         value of a binding (for_traversal.md §4)",
                        source.span,
                        source.to_text(),
                    ));
                }
                // A list literal of literals is a constant of the type
                // the port takes; one with an element computed per cycle
                // is a wire like any other expression (polydat_grammar.md
                // §2.5).
                Expr::ArrayLit(elements, span) if ListLiteral::of(elements, *span).is_ok() => {
                    let list = ListLiteral::of(elements, *span)?;
                    wire_types.push(list.natural_type().unwrap_or(PortType::VecI64));
                    wire_refs.push(WireRef::node(format!("__pending_{i}")));
                    pending.push((wire_refs.len() - 1, PendingArg::List { list, span: *span }));
                    continue;
                }
                _ => {}
            }
            // A record is no value a wire parameter takes.
            self.one_value(
                expr,
                ScalarRole::Argument {
                    func: &call.func,
                    param: &param_name(i),
                },
            )?;
            if conditioned && wire_refs.is_empty() {
                // A selection's condition: as written when it is an
                // unsigned integer or a `bool`, its truth otherwise, a
                // literal's included.
                let ty = infer_expr_type(expr, asm, self);
                let wire = self.compile_truth(asm, expr, ty, !is_unsigned_word(ty))?;
                wire_types.push(asm.wire_type(&wire).unwrap_or(PortType::U64));
                wire_refs.push(wire);
                continue;
            }
            if let Some(literal) = SlotLiteral::of(expr) {
                let negated = matches!(expr, Expr::UnaryNeg(..));
                wire_types.push(literal.natural_type(negated));
                wire_refs.push(WireRef::node(format!("__pending_{i}")));
                pending.push((
                    wire_refs.len() - 1,
                    PendingArg::Literal {
                        literal,
                        negated,
                        span: at,
                    },
                ));
                continue;
            }
            let wire = match expr {
                Expr::FieldAccess {
                    source,
                    field,
                    span,
                } => self.member_wire(asm, source, field, *span)?,
                other => self.compile_binop_operand(asm, other)?,
            };
            wire_types.push(asm.wire_type(&wire).unwrap_or(PortType::U64));
            wire_refs.push(wire);
        }

        // The build context names the binding under construction
        // (and its enclosing ones) for any node that records it,
        // such as a host's `control_set`.
        let context = self.build_context();
        let node = self.build_with_late(&mut const_args, &late, |consts| {
            build_node(&context, &call.func, &wire_refs, &wire_types, consts)
        })?;
        // A constant fixed only when the kernel is initialized: the
        // node the program runs over it (polydat_grammar.md §8).
        let node = if late.is_empty() {
            node
        } else {
            self.wrap_late(
                asm,
                &call.func,
                node,
                &late,
                &mut wire_refs,
                &wire_types,
                &const_args,
            )
        };
        let outs: Vec<(String, PortType)> = node
            .meta()
            .outs
            .iter()
            .map(|p| (p.name.clone(), p.typ))
            .collect();

        // Each literal now takes the type of the port it reaches, where
        // it is a value of it.
        let ports: Vec<PortType> = node.meta().wire_inputs().iter().map(|p| p.typ).collect();
        let mut literal_types: Vec<PortType> = Vec::with_capacity(pending.len());
        for (k, arg) in &pending {
            let port = ports.get(*k).copied().unwrap_or(wire_types[*k]);
            literal_types.push(match arg {
                PendingArg::Literal {
                    literal,
                    negated,
                    span,
                } => {
                    let natural = literal.natural_type(*negated);
                    if port == natural || port == PortType::Dyn {
                        natural
                    } else {
                        match literal.value_as(port) {
                            Ok(_) => port,
                            Err(StartRefusal::OutOfRange(given)) => {
                                return Err(format!(
                                    "{}: `{}`: the literal {} is no value of its \
                                     {} parameter `{}`: {}",
                                    span,
                                    call.func,
                                    literal.shown(),
                                    port.to_keyword(),
                                    wire_param(sig, *k),
                                    given.reason(port)
                                ));
                            }
                            Err(StartRefusal::Other(_)) => natural,
                        }
                    }
                }
                PendingArg::List { list, span } => {
                    if super::literal::element_type(port).is_some() {
                        port
                    } else {
                        list.natural_type().ok_or_else(|| list.untyped(*span))?
                    }
                }
            });
        }

        // The canonical call, which an identical call of a pure node in
        // this scope shares.
        let key = if self.share_calls && matches!(node.purity(), crate::ast::Purity::Pure) {
            let mut args: Vec<String> = Vec::with_capacity(wire_refs.len() + const_args.len());
            for (k, wire) in wire_refs.iter().enumerate() {
                args.push(match pending.iter().position(|(i, _)| *i == k) {
                    Some(at) => format!(
                        "literal:{}:{}",
                        literal_types[at].to_keyword(),
                        pending[at].1.key_text()
                    ),
                    None => format!("wire:{wire:?}"),
                });
            }
            args.extend(const_args.iter().map(const_key));
            // A trailing constant left out takes its default, so the call
            // that writes the default is the same call.
            for (i, p) in params.iter().enumerate() {
                let (Some(None), None, Some(text)) = (
                    matched.get(i),
                    defaults.get(i).and_then(Option::as_ref),
                    p.default,
                ) else {
                    continue;
                };
                let mut filled = Vec::new();
                let read = parse_default(p.name, text).and_then(|expr| {
                    self.const_argument(
                        &call.func,
                        p.name,
                        slot_of(i),
                        false,
                        &expr,
                        call.span,
                        &mut filled,
                    )
                });
                match read {
                    Ok(()) => args.extend(filled.iter().map(const_key)),
                    Err(_) => args.push(format!("default:{text}")),
                }
            }
            Some(CallKey {
                func: call.func.clone(),
                args,
            })
        } else {
            None
        };
        if let Some(found) = key.as_ref().and_then(|k| asm.shared_call(k)) {
            return Ok(PlacedCall {
                node: found.to_string(),
                outs,
                shared: true,
            });
        }

        for ((k, arg), ty) in pending.into_iter().zip(literal_types) {
            wire_refs[k] = match arg {
                PendingArg::Literal { literal, span, .. } => {
                    self.literal_wire(asm, literal, ty, span)?
                }
                PendingArg::List { list, span } => self.list_wire(asm, &list, ty, span)?,
            };
        }

        // Source-string call-site sugar: for each Handle-typed input
        // port whose wire produces a Str value, splice in the resolver
        // named by the function's `default_resolver` hint.
        self.auto_promote_handle_inputs(asm, &call.func, &*node, &mut wire_refs)?;

        let named = single.filter(|_| outs.len() == 1);
        let name = match named {
            Some(name) => name.to_string(),
            None => {
                let internal = format!("__destruct_{}", self.anon_counter);
                self.anon_counter += 1;
                internal
            }
        };
        asm.add_node(&name, node, wire_refs);
        asm.label_call(&name, call_label(self, call, targets));
        if named.is_some() {
            self.all_names.push(name.clone());
        }
        if let Some(key) = key {
            asm.share_call(key, &name);
        }
        Ok(PlacedCall {
            node: name,
            outs,
            shared: false,
        })
    }

    /// Fill the constant parameter `param` of `func`, of slot type
    /// `slot`, with `expr`, written at `at`: a literal as itself, `true`
    /// and `false` as a `bool`, a list literal's elements one constant
    /// at a time (a list parameter takes them so), and any other
    /// expression as the literal of the value it has when the program
    /// is built ([`Self::known_constant`]). The factory checks each by
    /// kind and constraint.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn const_argument(
        &self,
        func: &str,
        param: &str,
        slot: SlotType,
        takes_list: bool,
        expr: &Expr,
        at: Span,
        out: &mut Vec<ConstArg>,
    ) -> Result<(), String> {
        let known;
        let expr = if is_const_literal(expr) || matches!(expr, Expr::ArrayLit(..)) {
            expr
        } else {
            known = self.known_constant(func, param, slot, expr, at)?;
            &known
        };
        match expr {
            Expr::IntLit(v, _) => out.push(ConstArg::Int(*v)),
            Expr::FloatLit(v, _) => out.push(ConstArg::Float(*v)),
            Expr::StringLit(s, _) => out.push(ConstArg::Str(s.clone())),
            Expr::BoolLit(b, _) => out.push(ConstArg::Bool(*b)),
            Expr::UnaryNeg(inner, _) => match inner.as_ref() {
                Expr::FloatLit(v, _) => out.push(ConstArg::Float(-v)),
                // A negated integer is the float a constant reads it
                // as: an `f64` parameter takes it, a `u64` one refuses
                // it by kind.
                Expr::IntLit(v, _) => out.push(ConstArg::Float(-(*v as f64))),
                other => {
                    return Err(format!(
                        "{}: {func}: {param} takes a literal, and `-{}` is not one",
                        at,
                        super::pprint::pp_expr(other)
                    ));
                }
            },
            Expr::ArrayLit(elements, span) => {
                if !takes_list {
                    return Err(format!(
                        "{}: {func}: {param} expects {}, got a list",
                        at,
                        slot.type_name()
                    ));
                }
                let list = ListLiteral::of(elements, *span)?;
                for element in list.elements() {
                    out.push(match *element {
                        SlotLiteral::Int(n) if n >= 0 => ConstArg::Int(n as u64),
                        SlotLiteral::Int(n) => ConstArg::Float(n as f64),
                        SlotLiteral::Float(x) => ConstArg::Float(x),
                        SlotLiteral::Str(s) => ConstArg::Str(s.to_string()),
                        SlotLiteral::Bool(b) => ConstArg::Bool(b),
                    });
                }
            }
            other => {
                return Err(format!(
                    "{}: {func}: {param} takes a literal, and `{}` is not one",
                    at,
                    super::pprint::pp_expr(other)
                ));
            }
        }
        Ok(())
    }
}

/// The parameters of `sig` as matching reads them
/// ([`super::call_args::match_args`]).
fn call_params(sig: &'static registry::FuncSig) -> Vec<super::call_args::Param<'static>> {
    sig.params
        .iter()
        .map(|p| super::call_args::Param {
            name: p.name,
            required: p.required,
            // An optional constant's example is its declared default, as
            // program text (`ParamSpec::example`); an optional wire's is
            // its `wire_default`.
            default: if p.slot_type.is_const() {
                (!p.required && !p.example.is_empty()).then_some(p.example)
            } else {
                p.wire_default
            },
        })
        .collect()
}

/// The arguments of `call` matched to `params`, the parameters of `sig`
/// ([`call_params`]): one entry per parameter, then each further
/// positional argument of a variadic signature.
fn match_call<'e>(
    sig: &'static registry::FuncSig,
    call: &'e CallExpr,
    params: &[super::call_args::Param<'_>],
) -> Result<Vec<Option<&'e Expr>>, String> {
    super::call_args::match_args(
        &call.func,
        call.span,
        params,
        sig.is_variadic(),
        false,
        &call.args,
    )
}

/// The slot the `i`-th matched argument of a call of `sig` fills
/// ([`match_call`]): its parameter's, and past the parameters a
/// variadic signature's repeating one.
fn slot_at(sig: &'static registry::FuncSig, i: usize) -> SlotType {
    if let Some(p) = sig.params.get(i) {
        return p.slot_type;
    }
    match sig.arity {
        registry::Arity::VariadicWires { .. } => SlotType::Wire,
        registry::Arity::VariadicGroup { group, .. } if !group.is_empty() => {
            group[(i - sig.params.len()) % group.len()]
        }
        _ => sig.params.last().map_or(SlotType::Wire, |p| p.slot_type),
    }
}

/// The operands of an expression that its program must hold as
/// literals of their values rather than as wires of their types
/// ([`literal_reads`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LiteralReads {
    /// The names read inside an argument of a constant parameter of a
    /// library node, its `Const<…>` port: the bounds of `clamp`, the
    /// pattern of `regex_match`, the format of `printf`, and every other
    /// parameter the node reference lists as a constant. A value read
    /// there must be one the build knows, which a literal is and a wire
    /// is not.
    pub(crate) constant: Vec<String>,
    /// The names negated where they stand, `-n`: the negation of an
    /// integer literal is the `i64` it writes, and that of a `u64` wire
    /// is refused, since no integer type holds the negation of every
    /// `u64`.
    pub(crate) negated: Vec<String>,
}

/// The names of `names` that `expr` reads where a literal and a wire of
/// its type differ ([`LiteralReads`]), each read from the registry's
/// signature of the call it is an argument of. A call that names no
/// library node, or whose arguments do not match its signature, reads
/// its arguments as wires, and its compile refuses it for what it is.
pub(crate) fn literal_reads(expr: &Expr, names: &[&str]) -> LiteralReads {
    fn walk(expr: &Expr, constant: bool, names: &[&str], out: &mut LiteralReads) {
        let push = |list: &mut Vec<String>, name: &String| {
            if names.contains(&name.as_str()) && !list.contains(name) {
                list.push(name.clone());
            }
        };
        match expr {
            Expr::Ident(name, _) => {
                if constant {
                    push(&mut out.constant, name);
                }
            }
            Expr::Call(call) => {
                let matched = registry::lookup(&call.func).and_then(|sig| {
                    let params = call_params(sig);
                    match_call(sig, call, &params)
                        .ok()
                        .map(|matched| (sig, matched))
                });
                match matched {
                    Some((sig, matched)) => {
                        for (i, arg) in matched.into_iter().enumerate() {
                            if let Some(arg) = arg {
                                walk(arg, constant || slot_at(sig, i).is_const(), names, out);
                            }
                        }
                    }
                    None => {
                        for arg in &call.args {
                            match arg {
                                Arg::Positional(e) | Arg::Named(_, e) => {
                                    walk(e, constant, names, out)
                                }
                            }
                        }
                    }
                }
            }
            Expr::ArrayLit(items, _) => {
                for item in items {
                    walk(item, constant, names, out);
                }
            }
            Expr::BinOp(l, _, r) => {
                walk(l, constant, names, out);
                walk(r, constant, names, out);
            }
            Expr::UnaryNeg(e, _) => {
                if let Expr::Ident(name, _) = e.as_ref() {
                    push(&mut out.negated, name);
                }
                walk(e, constant, names, out)
            }
            Expr::UnaryBitNot(e, _) | Expr::Cast(e, _, _) | Expr::Member { base: e, .. } => {
                walk(e, constant, names, out)
            }
            Expr::IntLit(..)
            | Expr::FloatLit(..)
            | Expr::StringLit(..)
            | Expr::BoolLit(..)
            | Expr::FieldAccess { .. }
            | Expr::For(_)
            | Expr::Hole { .. } => {}
        }
    }
    let mut out = LiteralReads::default();
    walk(expr, false, names, &mut out);
    out
}

/// The name of the parameter a call's `k`-th wire fills, for a message.
fn wire_param(sig: &registry::FuncSig, k: usize) -> String {
    sig.params
        .iter()
        .filter(|p| p.slot_type.is_wire())
        .nth(k)
        .or_else(|| sig.params.iter().rfind(|p| p.slot_type.is_wire()))
        .map_or_else(|| format!("argument {}", k + 1), |p| p.name.to_string())
}

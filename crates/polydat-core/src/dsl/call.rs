// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering a call of a library node or a module (polydat_grammar.md
//! §8): the arguments matched to the parameters, each filling its
//! parameter by the rule of its kind.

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

impl Compiler {
    /// Lower a call of a library node or a module, `call`, to the node
    /// it builds, bound to `targets` (polydat_grammar.md §8).
    ///
    /// A module the program defines, and a name no library node has,
    /// is a module ([`Self::try_inline_module`]). A library call's
    /// arguments are matched to its parameters by position and by name
    /// ([`super::call_args::match_args`]); then each fills its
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
    ///   type where the port has one.
    /// - the condition of a selection (`select`, `select_u64`, …) is
    ///   read for its truth when it is not an unsigned integer or a
    ///   `bool` ([`Self::compile_truth`]).
    pub(super) fn compile_call(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
    ) -> Result<(), String> {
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
        let params: Vec<super::call_args::Param<'_>> = sig
            .params
            .iter()
            .map(|p| super::call_args::Param {
                name: p.name,
                required: p.required,
                // An optional constant's example is its declared
                // default, as program text (`ParamSpec::example`).
                default: (p.slot_type.is_const() && !p.required && !p.example.is_empty())
                    .then_some(p.example),
            })
            .collect();
        let matched = super::call_args::match_args(
            &call.func,
            call.span,
            &params,
            sig.is_variadic(),
            false,
            &call.args,
        )?;
        // The slot each matched argument fills: its parameter's, and
        // past the parameters a variadic signature's repeating one.
        let group: Vec<SlotType> = match sig.arity {
            registry::Arity::VariadicGroup { group, .. } => group.to_vec(),
            _ => Vec::new(),
        };
        let slot_of = |i: usize| -> SlotType {
            if let Some(p) = sig.params.get(i) {
                return p.slot_type;
            }
            match sig.arity {
                registry::Arity::VariadicWires { .. } => SlotType::Wire,
                registry::Arity::VariadicGroup { .. } if !group.is_empty() => {
                    group[(i - sig.params.len()) % group.len()]
                }
                _ => sig.params.last().map_or(SlotType::Wire, |p| p.slot_type),
            }
        };
        let param_name = |i: usize| -> String {
            sig.params
                .get(i)
                .or(sig.params.last())
                .map_or_else(|| format!("argument {}", i + 1), |p| p.name.to_string())
        };
        let conditioned = registry::overload(&call.func).is_some_and(|o| o.conditioned());
        // A constant the call leaves out before one it gives takes its
        // default, compiled as if the call had written it, so every
        // later constant keeps its position.
        let last_given = matched.iter().rposition(Option::is_some);
        let defaults: Vec<Option<Expr>> = params
            .iter()
            .enumerate()
            .map(|(i, p)| match (matched.get(i), p.default) {
                (Some(None), Some(text)) if last_given.is_some_and(|last| last > i) => {
                    let parsed = super::lexer::lex(text).and_then(super::parser::parse_expression);
                    Some(parsed.map_err(|e| {
                        format!(
                            "`{}`: the default of `{}`, {text}, does not read as a value: {e}",
                            call.func, p.name
                        )
                    }))
                    .transpose()
                }
                _ => Ok(None),
            })
            .collect::<Result<_, String>>()?;

        let mut wire_refs: Vec<WireRef> = Vec::new();
        let mut wire_types: Vec<PortType> = Vec::new();
        let mut pending: Vec<(usize, PendingArg<'_>)> = Vec::new();
        let mut const_args: Vec<ConstArg> = Vec::new();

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
                        "line {}, col {}: `for {}`: a `for` producer compiles only as the whole \
                         value of a binding (for_traversal.md §4)",
                        source.span.line,
                        source.span.col,
                        source.to_text(),
                    ));
                }
                Expr::ArrayLit(elements, span) => {
                    let list = ListLiteral::of(elements, *span)?;
                    wire_types.push(list.natural_type().unwrap_or(PortType::VecI64));
                    wire_refs.push(WireRef::node(format!("__pending_{i}")));
                    pending.push((wire_refs.len() - 1, PendingArg::List { list, span: *span }));
                    continue;
                }
                _ => {}
            }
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
                } => self.projection_wire(asm, source, field, *span),
                other => self.compile_binop_operand(asm, other)?,
            };
            wire_types.push(asm.wire_type(&wire).unwrap_or(PortType::U64));
            wire_refs.push(wire);
        }

        // The build context names the binding under construction
        // (and its enclosing ones) for any node that records it,
        // such as a host's `control_set`.
        let node = build_node(
            &self.build_context(),
            &call.func,
            &wire_refs,
            &wire_types,
            &const_args,
        )?;

        // Each literal now takes the type of the port it reaches, where
        // it is a value of it.
        let ports: Vec<PortType> = node.meta().wire_inputs().iter().map(|p| p.typ).collect();
        for (k, arg) in pending {
            let port = ports.get(k).copied().unwrap_or(wire_types[k]);
            wire_refs[k] = match arg {
                PendingArg::Literal {
                    literal,
                    negated,
                    span,
                } => {
                    let natural = literal.natural_type(negated);
                    let ty = if port == natural || port == PortType::Dyn {
                        natural
                    } else {
                        match literal.value_as(port) {
                            Ok(_) => port,
                            Err(StartRefusal::OutOfRange(given)) => {
                                return Err(format!(
                                    "line {}, col {}: `{}`: the literal {} is no value of its \
                                     {} parameter `{}`: {}",
                                    span.line,
                                    span.col,
                                    call.func,
                                    literal.shown(),
                                    port.to_keyword(),
                                    wire_param(sig, k),
                                    given.reason(port)
                                ));
                            }
                            Err(StartRefusal::Other(_)) => natural,
                        }
                    };
                    self.literal_wire(asm, literal, ty, span)?
                }
                PendingArg::List { list, span } => {
                    let ty = if super::literal::element_type(port).is_some() {
                        port
                    } else {
                        list.natural_type().ok_or_else(|| list.untyped(span))?
                    };
                    self.list_wire(asm, &list, ty, span)?
                }
            };
        }

        // Source-string call-site sugar: for each Handle-typed input
        // port whose wire produces a Str value, splice in the resolver
        // named by the function's `default_resolver` hint.
        self.auto_promote_handle_inputs(asm, &call.func, &*node, &mut wire_refs)?;

        if targets.len() == 1 {
            asm.add_node(&targets[0], node, wire_refs);
            self.all_names.push(targets[0].clone());
        } else {
            // Multi-output: the node under an internal name, and a
            // passthrough per destructured target of that output
            // port's own type, so a heterogeneous tuple (`stability`'s
            // `(f64, bool)`) resolves.
            // A call binds no more targets than the node has outputs, as
            // a module's call binds no more than the module has.
            let outs = &node.meta().outs;
            if targets.len() > outs.len() {
                let names = outs
                    .iter()
                    .map(|p| format!("`{}`", p.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "line {}, col {}: `{}` has {} output{} ({names}), and {} targets bind it",
                    call.span.line,
                    call.span.col,
                    call.func,
                    outs.len(),
                    if outs.len() == 1 { "" } else { "s" },
                    targets.len()
                ));
            }
            let out_types: Vec<PortType> = outs.iter().map(|p| p.typ).collect();
            let internal_name = format!("__destruct_{}", self.anon_counter);
            self.anon_counter += 1;
            asm.add_node(&internal_name, node, wire_refs);
            for (i, (target, ty)) in targets.iter().zip(out_types).enumerate() {
                asm.add_node(
                    target,
                    Box::new(Identity::new(ty)),
                    vec![WireRef::node_port(&internal_name, i)],
                );
                self.all_names.push(target.clone());
            }
        }
        Ok(())
    }

    /// Fill the constant parameter `param` of `func`, of slot type
    /// `slot`, with `expr`, written at `at`: a literal as itself, `true`
    /// and `false` as a `bool`, a list literal's elements one constant
    /// at a time (a list parameter takes them so), and any other
    /// expression as the literal of the value it has when the program
    /// is built ([`Self::known_constant`]). The factory checks each by
    /// kind and constraint.
    #[allow(clippy::too_many_arguments)]
    fn const_argument(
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
                        "line {}, col {}: {func}: {param} takes a literal, and `-{}` is not one",
                        at.line,
                        at.col,
                        super::pprint::pp_expr(other)
                    ));
                }
            },
            Expr::ArrayLit(elements, span) => {
                if !takes_list {
                    return Err(format!(
                        "line {}, col {}: {func}: {param} expects {}, got a list",
                        at.line,
                        at.col,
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
                    "line {}, col {}: {func}: {param} takes a literal, and `{}` is not one",
                    at.line,
                    at.col,
                    super::pprint::pp_expr(other)
                ));
            }
        }
        Ok(())
    }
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
